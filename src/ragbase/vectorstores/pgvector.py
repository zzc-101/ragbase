"""pgvector 后端：基于远程 PostgreSQL + pgvector 扩展的向量存储。

- 与 Chroma / Qdrant 实现完全一致的 VectorStore 协议，支持多知识库与组件版按代隔离（collection 列区分）。
- 首次使用时自动尝试创建 vector 扩展（若非 superuser 且扩展已由管理员预先安装，会自动跳过建扩展并继续）。
- 集合存在性由 ragbase_vector_collections 元数据表记录，与 Chroma / Qdrant 的 exists() / reset() 语义一致。
- 距离使用余弦距离 (<=>)，query() 返回余弦相似度 1 - distance（降序，最相似在前）。
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator, Sequence

from ragbase.db.postgres import connect_raw_postgres, mask_dsn
from ragbase.vectorstores.base import ITER_BATCH_SIZE, Hit, Record, clean_metadata

logger = logging.getLogger(__name__)

_registry_lock = threading.Lock()
_clients: dict[tuple[str, str | None], tuple[object, threading.RLock, bool]] = {}


def _format_vector(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.8g}" for v in values) + "]"


def _parse_vector(raw) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        return [float(x) for x in text.split(",")] if text else []
    return [float(x) for x in raw]


def _ensure_schema_objects(conn) -> None:
    """确保 pgvector 扩展和底层表存在；非 superuser 账号在扩展已安装时不会失败。"""
    with conn.cursor() as cur:
        try:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except Exception as exc:
            # 某些托管 PG 账号无 CREATE EXTENSION 权限，检查 vector 类型是否已预先安装
            cur.execute("SELECT 1 FROM pg_type WHERE typname = 'vector'")
            if cur.fetchone() is None:
                raise RuntimeError(
                    f"PostgreSQL 未安装 pgvector 扩展且当前账号无权自动创建：{exc}。"
                    "请联系管理员执行 CREATE EXTENSION vector"
                ) from exc
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ragbase_vector_collections (
                collection TEXT PRIMARY KEY,
                dim INTEGER NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ragbase_vectors (
                collection TEXT NOT NULL,
                id TEXT NOT NULL,
                embedding vector NOT NULL,
                document TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                PRIMARY KEY (collection, id)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_ragbase_vectors_collection "
            "ON ragbase_vectors (collection)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_ragbase_vectors_source "
            "ON ragbase_vectors (collection, (metadata->>'source'))"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_ragbase_vectors_fid "
            "ON ragbase_vectors (collection, (metadata->>'fid'))"
        )


def _acquire(url: str, schema: str | None) -> tuple[object, threading.RLock]:
    key = (url, schema)
    with _registry_lock:
        entry = _clients.get(key)
        if entry is None:
            conn = connect_raw_postgres(url, schema=schema, autocommit=True)
            lock = threading.RLock()
            _clients[key] = (conn, lock, False)
            return conn, lock
        return entry[0], entry[1]


def _ensure_ready(url: str, schema: str | None) -> tuple[object, threading.RLock]:
    key = (url, schema)
    conn, lock = _acquire(url, schema)
    with lock:
        with _registry_lock:
            entry = _clients.get(key)
            initialized = entry[2] if entry else False
        if not initialized:
            _ensure_schema_objects(conn)
            with _registry_lock:
                if key in _clients:
                    _clients[key] = (conn, lock, True)
    return conn, lock


def _release(url: str, schema: str | None) -> None:
    key = (url, schema)
    with _registry_lock:
        entry = _clients.pop(key, None)
    if entry is not None:
        conn, lock, _ = entry
        with lock:
            conn.close()


class PgVectorStore:
    name = "pgvector"

    def __init__(self, url: str, collection: str = "rag", schema: str | None = None):
        if not url or not url.strip():
            raise ValueError("PgVectorStore 需要配置 RAG_PGVECTOR_URL（或 RAG_DB_URL）")
        self.url = url.strip()
        self.collection_name = collection
        self.schema = schema
        self.location = mask_dsn(self.url) + (f" (schema={schema})" if schema else "")

    def _call(self, func):
        conn, lock = _ensure_ready(self.url, self.schema)
        with lock:
            return func(conn)

    # ---- VectorStore ------------------------------------------------------------------------

    def exists(self) -> bool:
        def run(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM ragbase_vector_collections WHERE collection = %s",
                    (self.collection_name,),
                )
                return cur.fetchone() is not None

        return self._call(run)

    def count(self) -> int:
        def run(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM ragbase_vectors WHERE collection = %s",
                    (self.collection_name,),
                )
                return int(cur.fetchone()[0])

        return self._call(run)

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[dict],
    ) -> None:
        if not ids:
            return
        dim = len(embeddings[0])
        rows = [
            (
                self.collection_name,
                chunk_id,
                _format_vector(vec),
                text or "",
                json.dumps(clean_metadata(meta or {}), ensure_ascii=False),
            )
            for chunk_id, vec, text, meta in zip(ids, embeddings, documents, metadatas)
        ]

        def run(conn):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO ragbase_vector_collections (collection, dim) VALUES (%s, %s) "
                        "ON CONFLICT (collection) DO UPDATE SET dim = excluded.dim",
                        (self.collection_name, dim),
                    )
                    cur.executemany(
                        """
                        INSERT INTO ragbase_vectors (collection, id, embedding, document, metadata)
                        VALUES (%s, %s, %s::vector, %s, %s::jsonb)
                        ON CONFLICT (collection, id) DO UPDATE SET
                            embedding = excluded.embedding,
                            document = excluded.document,
                            metadata = excluded.metadata
                        """,
                        rows,
                    )

        self._call(run)

    def delete(self, ids: Sequence[str]) -> None:
        id_list = list(ids)
        if not id_list:
            return

        def run(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM ragbase_vectors WHERE collection = %s AND id = ANY(%s)",
                    (self.collection_name, id_list),
                )

        self._call(run)

    def ids_where(self, fid: str | None = None, sources: Sequence[str] | None = None) -> list[str]:
        clauses = []
        params: list = [self.collection_name]
        if fid:
            clauses.append("metadata->>'fid' = %s")
            params.append(fid)
        if sources:
            clauses.append("metadata->>'source' = ANY(%s)")
            params.append(list(sources))
        if not clauses:
            return []
        where = " OR ".join(clauses)

        def run(conn):
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT id FROM ragbase_vectors WHERE collection = %s AND ({where})",
                    tuple(params),
                )
                return [row[0] for row in cur.fetchall()]

        return self._call(run)

    def all_ids(self) -> list[str]:
        def run(conn):
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM ragbase_vectors WHERE collection = %s",
                    (self.collection_name,),
                )
                return [row[0] for row in cur.fetchall()]

        return self._call(run)

    def query(self, embedding: Sequence[float], k: int, sources: Sequence[str] | None = None) -> list[Hit]:
        if k <= 0:
            return []
        if sources is not None and not sources:
            return []
        vec_literal = _format_vector(embedding)

        def run(conn):
            with conn.cursor() as cur:
                if sources is not None:
                    cur.execute(
                        """
                        SELECT id, document, metadata, (embedding <=> %s::vector) AS distance
                        FROM ragbase_vectors
                        WHERE collection = %s AND metadata->>'source' = ANY(%s)
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (vec_literal, self.collection_name, list(sources), vec_literal, k),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, document, metadata, (embedding <=> %s::vector) AS distance
                        FROM ragbase_vectors
                        WHERE collection = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (vec_literal, self.collection_name, vec_literal, k),
                    )
                return cur.fetchall()

        return [
            Hit(
                id=row[0],
                text=row[1] or "",
                metadata=row[2] if isinstance(row[2], dict) else (json.loads(row[2]) if row[2] else {}),
                score=1.0 - float(row[3]),
            )
            for row in self._call(run)
        ]

    def iter_all(self, batch_size: int = ITER_BATCH_SIZE, with_vectors: bool = False) -> Iterator[Record]:
        last_id = ""
        cols = "id, document, metadata, embedding::text" if with_vectors else "id, document, metadata"
        while True:

            def run(conn, after=last_id):
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT {cols} FROM ragbase_vectors "
                        "WHERE collection = %s AND id > %s ORDER BY id LIMIT %s",
                        (self.collection_name, after, batch_size),
                    )
                    return cur.fetchall()

            rows = self._call(run)
            if not rows:
                return
            for row in rows:
                meta = row[2] if isinstance(row[2], dict) else (json.loads(row[2]) if row[2] else {})
                yield Record(
                    id=row[0],
                    text=row[1] or "",
                    metadata=meta,
                    vector=_parse_vector(row[3]) if with_vectors else None,
                )
            last_id = rows[-1][0]
            if len(rows) < batch_size:
                return

    def copy_from(self, source_collection: str, *, exclude_source: str | None = None) -> int:
        """在 PostgreSQL 服务端直接复制旧代集合的向量到当前集合（零网络回传），返回复制条数。"""
        def run(conn):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT dim FROM ragbase_vector_collections WHERE collection = %s",
                        (source_collection,),
                    )
                    meta_row = cur.fetchone()
                    if meta_row is None:
                        return 0
                    dim = int(meta_row[0])
                    if exclude_source is not None:
                        cur.execute(
                            """
                            INSERT INTO ragbase_vectors (collection, id, embedding, document, metadata)
                            SELECT %s, id, embedding, document, metadata
                            FROM ragbase_vectors
                            WHERE collection = %s AND COALESCE(metadata->>'source', '') <> %s
                            """,
                            (self.collection_name, source_collection, exclude_source),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO ragbase_vectors (collection, id, embedding, document, metadata)
                            SELECT %s, id, embedding, document, metadata
                            FROM ragbase_vectors
                            WHERE collection = %s
                            """,
                            (self.collection_name, source_collection),
                        )
                    copied = cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0
                    if copied > 0:
                        cur.execute(
                            "INSERT INTO ragbase_vector_collections (collection, dim) VALUES (%s, %s) "
                            "ON CONFLICT (collection) DO UPDATE SET dim = excluded.dim",
                            (self.collection_name, dim),
                        )
                    return copied

        return self._call(run)

    def reset(self) -> None:
        def run(conn):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM ragbase_vectors WHERE collection = %s", (self.collection_name,))
                    cur.execute("DELETE FROM ragbase_vector_collections WHERE collection = %s", (self.collection_name,))

        self._call(run)

    def close(self) -> None:
        """pgvector 服务端连接由进程内连接池复用，单次 store.close() 无需断开整个共享连接。"""

    @classmethod
    def purge_prefix(cls, url: str, prefix: str, keep: str | None = None, schema: str | None = None) -> None:
        """删除以 prefix 开头的旧代集合（组件版原子发布回收旧代专用）。"""
        conn, lock = _ensure_ready(url.strip(), schema)
        pattern = prefix + "%"
        with lock:
            with conn.transaction():
                with conn.cursor() as cur:
                    if keep:
                        cur.execute(
                            "DELETE FROM ragbase_vectors WHERE collection LIKE %s AND collection <> %s",
                            (pattern, keep),
                        )
                        cur.execute(
                            "DELETE FROM ragbase_vector_collections WHERE collection LIKE %s AND collection <> %s",
                            (pattern, keep),
                        )
                    else:
                        cur.execute("DELETE FROM ragbase_vectors WHERE collection LIKE %s", (pattern,))
                        cur.execute("DELETE FROM ragbase_vector_collections WHERE collection LIKE %s", (pattern,))

    @classmethod
    def close_all(cls, url: str | None = None, schema: str | None = None) -> None:
        if url is not None:
            _release(url.strip(), schema)
            return
        with _registry_lock:
            keys = list(_clients.keys())
        for u, s in keys:
            _release(u, s)
