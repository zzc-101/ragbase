"""PostgreSQL 与 pgvector 适配层单元测试（无需真实外部 PG 实例即可运行）。"""
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from ragbase.config import InternalSettings, Settings
from ragbase.db.migrations import INTERNAL_MIGRATIONS, MIGRATIONS, PG_INTERNAL_MIGRATIONS, PG_MIGRATIONS
from ragbase.db.postgres import PgRow, convert_placeholders, is_postgres_url, mask_dsn
from ragbase.internal.service import validate as validate_internal
from ragbase.vectorstores import create_vector_store
from ragbase.vectorstores.pgvector import PgVectorStore, _format_vector, _parse_vector


# ---- 1. 配置与辅助函数 ---------------------------------------------------------------------

def test_dsn_and_placeholder_conversion():
    assert is_postgres_url("postgresql://u:p@127.0.0.1:5432/db")
    assert is_postgres_url("postgres://u:p@host/db")
    assert not is_postgres_url("/tmp/ragbase.db")
    assert not is_postgres_url(":memory:")

    assert mask_dsn("postgresql://alice:s3cr3t@db.internal:5432/ragbase") == "postgresql://alice:***@db.internal:5432/ragbase"
    assert mask_dsn("postgresql://alice@db.internal:5432/ragbase") == "postgresql://alice@db.internal:5432/ragbase"

    assert convert_placeholders("SELECT * FROM t WHERE a = ? AND b = ?") == "SELECT * FROM t WHERE a = %s AND b = %s"
    assert convert_placeholders("SELECT '?' AS q, * FROM t WHERE x = ?") == "SELECT '?' AS q, * FROM t WHERE x = %s"
    assert convert_placeholders("SELECT 'it''s ?' AS q, * FROM t WHERE x LIKE '%foo%' AND y = ?") == (
        "SELECT 'it''s ?' AS q, * FROM t WHERE x LIKE '%%foo%%' AND y = %s"
    )

    row = PgRow(["id", "name"], (42, "demo"))
    assert row["id"] == 42 and row["name"] == "demo"
    assert row[0] == 42 and row[1] == "demo"


def test_settings_pg_and_pgvector_fallback():
    s = Settings(
        _env_file=None,
        db_url="postgresql://u:p@pg.local:5432/app",
        db_schema="ragbase_app",
        vector_store="pgvector",
    )
    assert s.effective_pgvector_url() == "postgresql://u:p@pg.local:5432/app"
    assert s.effective_pgvector_schema() == "ragbase_app"

    s2 = Settings(
        _env_file=None,
        db_url="postgresql://u:p@pg.local:5432/app",
        db_schema="ragbase_app",
        vector_store="pgvector",
        pgvector_url="postgresql://v:p@vec.local:5432/vec",
        pgvector_schema="vec_schema",
    )
    assert s2.effective_pgvector_url() == "postgresql://v:p@vec.local:5432/vec"
    assert s2.effective_pgvector_schema() == "vec_schema"

    for bad_schema in ("123bad", "bad-name", "a; DROP TABLE x"):
        try:
            Settings(_env_file=None, db_schema=bad_schema)
        except Exception:
            continue
        raise AssertionError(f"非法 schema 未被拦截: {bad_schema}")


def test_factory_pgvector_and_internal_validate():
    s = Settings(_env_file=None, vector_store="pgvector", db_url="postgresql://u:p@127.0.0.1:5432/app", db_schema="s1")
    store = create_vector_store(s)
    assert isinstance(store, PgVectorStore)
    assert store.collection_name == "rag"
    assert store.schema == "s1"
    assert "***" in store.location and "p@" not in store.location

    try:
        create_vector_store(Settings(_env_file=None, vector_store="pgvector"))
    except ValueError:
        pass
    else:
        raise AssertionError("缺少 pgvector URL 时应抛 ValueError")

    # 组件版放行 pgvector（带 URL），拒绝无 URL 的 pgvector
    base = dict(
        internal_enabled=True,
        internal_token="0123456789abcdef0123456789abcdef",
        internal_root=Path("/tmp/ragbase-pg-internal-root-test"),
        embedding_provider="openai",
        embedding_base_url="http://127.0.0.1:18082/v1",
        reranker_provider="none",
        vector_store="pgvector",
    )
    try:
        validate_internal(InternalSettings(_env_file=None, **base))
    except ValueError:
        pass
    else:
        raise AssertionError("组件版 pgvector 缺少 URL 应拒绝")

    ok_settings = InternalSettings(_env_file=None, db_url="postgresql://u:p@127.0.0.1:5432/app", **base)
    assert validate_internal(ok_settings) == Path("/tmp/ragbase-pg-internal-root-test").resolve()


def test_migration_parity():
    assert len(PG_MIGRATIONS) == len(MIGRATIONS)
    assert len(PG_INTERNAL_MIGRATIONS) == len(INTERNAL_MIGRATIONS)

    executed = []

    class DummyConn:
        def execute(self, sql, params=()):
            executed.append(sql)

    for step in PG_MIGRATIONS + PG_INTERNAL_MIGRATIONS:
        step(DummyConn())

    joined = "\n".join(executed)
    assert "AUTOINCREMENT" not in joined
    assert "PRAGMA" not in joined
    assert "seq BIGSERIAL NOT NULL" in joined


# ---- 2. PgVectorStore 内存模拟后端：验证全部 VectorStore 协议方法 ----------------------------

class _FakePgCursor:
    def __init__(self, state):
        self.state = state
        self._rows = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        self._rows = []
        self.rowcount = 0
        if s.startswith("CREATE ") or s.startswith("SELECT 1 FROM pg_type"):
            return
        if "FROM ragbase_vector_collections WHERE collection = %s" in s and s.startswith("SELECT 1"):
            col = params[0]
            self._rows = [(1,)] if col in self.state["collections"] else []
        elif s.startswith("SELECT dim FROM ragbase_vector_collections WHERE collection = %s"):
            col = params[0]
            self._rows = [(self.state["collections"][col],)] if col in self.state["collections"] else []
        elif s.startswith("INSERT INTO ragbase_vector_collections"):
            col, dim = params
            self.state["collections"][col] = dim
        elif s.startswith("INSERT INTO ragbase_vectors") and "SELECT %s, id, embedding, document, metadata" in s:
            dst = params[0]
            src = params[1]
            exclude = params[2] if len(params) > 2 else None
            copied = 0
            for (c, cid), rec in list(self.state["vectors"].items()):
                if c != src:
                    continue
                if exclude is not None and rec["metadata"].get("source") == exclude:
                    continue
                self.state["vectors"][(dst, cid)] = {
                    "embedding": list(rec["embedding"]),
                    "document": rec["document"],
                    "metadata": dict(rec["metadata"]),
                }
                copied += 1
            self.rowcount = copied
        elif s.startswith("SELECT COUNT(*) FROM ragbase_vectors WHERE collection = %s"):
            col = params[0]
            self._rows = [(sum(1 for (c, _) in self.state["vectors"] if c == col),)]
        elif s.startswith("DELETE FROM ragbase_vectors WHERE collection = %s AND id = ANY(%s)"):
            col, ids = params
            for cid in ids:
                self.state["vectors"].pop((col, cid), None)
        elif s.startswith("DELETE FROM ragbase_vectors WHERE collection = %s"):
            col = params[0]
            for k in [k for k in self.state["vectors"] if k[0] == col]:
                del self.state["vectors"][k]
        elif s.startswith("DELETE FROM ragbase_vector_collections WHERE collection = %s"):
            self.state["collections"].pop(params[0], None)
        elif s.startswith("DELETE FROM ragbase_vectors WHERE collection LIKE %s"):
            prefix = params[0].rstrip("%")
            keep = params[1] if len(params) > 1 else None
            for k in [k for k in self.state["vectors"] if k[0].startswith(prefix) and k[0] != keep]:
                del self.state["vectors"][k]
        elif s.startswith("DELETE FROM ragbase_vector_collections WHERE collection LIKE %s"):
            prefix = params[0].rstrip("%")
            keep = params[1] if len(params) > 1 else None
            for c in [c for c in self.state["collections"] if c.startswith(prefix) and c != keep]:
                del self.state["collections"][c]
        elif s.startswith("SELECT id FROM ragbase_vectors WHERE collection = %s AND ("):
            col = params[0]
            rest = params[1:]
            has_fid = "metadata->>'fid' = %s" in s
            has_src = "metadata->>'source' = ANY(%s)" in s
            fid = rest[0] if has_fid else None
            sources = set(rest[-1]) if has_src else set()
            matched = []
            for (c, cid), rec in self.state["vectors"].items():
                if c != col:
                    continue
                ok = (has_fid and rec["metadata"].get("fid") == fid) or (
                    has_src and rec["metadata"].get("source") in sources
                )
                if ok:
                    matched.append((cid,))
            self._rows = matched
        elif s.startswith("SELECT id FROM ragbase_vectors WHERE collection = %s"):
            col = params[0]
            self._rows = [(cid,) for (c, cid) in self.state["vectors"] if c == col]
        elif "(embedding <=> %s::vector) AS distance" in s:
            qvec = _parse_vector(params[0])
            col = params[1]
            if "metadata->>'source' = ANY(%s)" in s:
                sources = set(params[2])
                limit = params[4]
            else:
                sources = None
                limit = params[3]

            def cosine_dist(a, b):
                dot = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a)) or 1.0
                nb = math.sqrt(sum(y * y for y in b)) or 1.0
                return 1.0 - dot / (na * nb)

            scored = []
            for (c, cid), rec in self.state["vectors"].items():
                if c != col:
                    continue
                if sources is not None and rec["metadata"].get("source") not in sources:
                    continue
                dist = cosine_dist(rec["embedding"], qvec)
                scored.append((dist, cid, rec["document"], rec["metadata"]))
            scored.sort(key=lambda item: item[0])
            self._rows = [(cid, doc, meta, dist) for dist, cid, doc, meta in scored[:limit]]
        elif "WHERE collection = %s AND id > %s ORDER BY id LIMIT %s" in s:
            col, after, limit = params
            with_vec = "embedding::text" in s
            items = sorted((cid, rec) for (c, cid), rec in self.state["vectors"].items() if c == col and cid > after)
            self._rows = [
                (cid, rec["document"], rec["metadata"], _format_vector(rec["embedding"])) if with_vec
                else (cid, rec["document"], rec["metadata"])
                for cid, rec in items[:limit]
            ]
        else:
            raise AssertionError(f"未处理的 SQL: {s}")

    def executemany(self, sql, rows):
        assert "INSERT INTO ragbase_vectors" in sql
        for col, cid, vec_str, doc, meta_json in rows:
            self.state["vectors"][(col, cid)] = {
                "embedding": _parse_vector(vec_str),
                "document": doc,
                "metadata": json.loads(meta_json),
            }

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _FakePgConn:
    def __init__(self, state):
        self.state = state

    def cursor(self):
        return _FakePgCursor(self.state)

    @contextmanager
    def transaction(self):
        yield

    def close(self):
        pass


def test_pgvector_store_protocol_and_purge():
    state = {"collections": {}, "vectors": {}}
    conn = _FakePgConn(state)
    url = "postgresql://u:p@127.0.0.1:5432/app"

    with patch("ragbase.vectorstores.pgvector.connect_raw_postgres", return_value=conn):
        PgVectorStore.close_all()
        store = PgVectorStore(url=url, collection="col_1:gen_a", schema="ragbase")
        assert not store.exists()
        assert store.count() == 0

        store.upsert(
            ids=["c1", "c2", "c3"],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],
            documents=["退货政策", "支付方式", "七天无理由"],
            metadatas=[
                {"source": "doc_a", "fid": "f1", "page": 1},
                {"source": "doc_b", "fid": "f2", "page": 2},
                {"source": "doc_a", "fid": "f1", "page": 3},
            ],
        )
        assert store.exists()
        assert store.count() == 3
        assert set(store.all_ids()) == {"c1", "c2", "c3"}
        assert set(store.ids_where(fid="f1")) == {"c1", "c3"}
        assert set(store.ids_where(sources=["doc_b"])) == {"c2"}

        hits = store.query([1.0, 0.0], k=2)
        assert [h.id for h in hits] == ["c1", "c3"]
        assert hits[0].score > hits[1].score

        filtered = store.query([1.0, 0.0], k=2, sources=["doc_b"])
        assert [h.id for h in filtered] == ["c2"]

        records = list(store.iter_all(batch_size=2, with_vectors=True))
        assert [r.id for r in records] == ["c1", "c2", "c3"]
        assert records[0].vector == [1.0, 0.0]

        store.delete(["c2"])
        assert store.count() == 2

        # 服务端零回传复制并验证 exclude_source 过滤，再验证 purge_prefix 只保留最新代
        store_b = PgVectorStore(url=url, collection="col_1:gen_b", schema="ragbase")
        copied = store_b.copy_from("col_1:gen_a", exclude_source="doc_x")
        assert copied == 2 and store_b.count() == 2
        store_c = PgVectorStore(url=url, collection="col_1:gen_c", schema="ragbase")
        assert store_c.copy_from("col_1:gen_a", exclude_source="doc_a") == 0 and store_c.count() == 0
        store_b.upsert(["c9"], [[0.0, 1.0]], ["新版"], [{"source": "doc_c"}])
        assert store_b.count() == 3

        PgVectorStore.purge_prefix(url, prefix="col_1:", keep="col_1:gen_b", schema="ragbase")
        assert not store.exists() and store.count() == 0
        assert not store_c.exists() and store_c.count() == 0
        assert store_b.exists() and store_b.count() == 3

        store_b.reset()
        assert not store_b.exists() and store_b.count() == 0
        PgVectorStore.close_all()


def test_pg_connection_pool():
    from concurrent.futures import ThreadPoolExecutor
    import time
    from ragbase.db.postgres import PgConnectionPool

    created = []
    closed = []

    class DummyConn:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False
            self.broken = False

        def close(self):
            if not self.closed:
                self.closed = True
                closed.append(self.idx)

    def make_conn():
        c = DummyConn(len(created))
        created.append(c)
        return c

    pool = PgConnectionPool(make_conn, max_size=3)

    # 并发借用 6 次（max_size=3），验证连接复用且总数不超过 3
    def worker(_):
        with pool.acquire() as conn:
            time.sleep(0.02)
            return conn.idx

    with ThreadPoolExecutor(6) as ex:
        ids = list(ex.map(worker, range(6)))
    assert len(created) <= 3 and len(ids) == 6

    # 断连连接在归还时自动关闭并剔除，下次借用会新建健康连接
    with pool.acquire() as conn:
        broken_idx = conn.idx
        conn.broken = True
    assert broken_idx in closed

    pool.close()
    assert len(closed) == len(created)


if __name__ == "__main__":
    tests = [fn for name, fn in globals().items() if name.startswith("test_")]
    for fn in tests:
        fn()
        print("通过：" + fn.__name__)
    print(f"共 {len(tests)} 项测试通过")
