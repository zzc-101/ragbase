"""空间目录与幂等写事务。"""
import fcntl
import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

from ragbase.config import db_file, project_home
from ragbase.db import Database
from ragbase.db.migrations import INTERNAL_MIGRATIONS
from ragbase.internal.index import Index, ParseFailed, UnusableIndex, citation, preview
from ragbase.models.api_client import ProviderError, measure_usage
from ragbase.models.factory import provider_problems


logger = logging.getLogger("ragbase.internal")
BUSY = "status IN ('pending','running')"


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def slicing(row, overrides):
    config = json.loads(row["config"]) | overrides
    if None in overrides.values() or config["chunk_overlap"] >= config["chunk_size"]:
        raise Failure()
    return {key: config[key] for key in ("chunk_size", "chunk_overlap")}


class Failure(Exception):
    def __init__(self, status=422, key="INVALID_ARGUMENT"):
        self.status = status
        self.key = key
        self.retryable = status in (429, 503, 504) or key == "KB_BUSY"


def validate(settings):
    token = settings.internal_token
    value = token.get_secret_value() if token else ""
    if (not settings.internal_enabled or len(value) < 16 or not value.isascii()
            or not value.isprintable() or " " in value or len(set(value)) < 5
            or any(x in value.lower() for x in ("changeme", "change-me", "replace", "placeholder"))
            or token == settings.api_key):
        raise ValueError("内部服务未启用或服务令牌无效")
    if settings.vector_store not in ("chroma", "pgvector") or settings.uses_local_models or provider_problems(settings):
        raise ValueError("内部服务仅支持 Chroma 或 pgvector、远程向量化和远程精排或关闭精排")
    if settings.vector_store == "pgvector" and not settings.effective_pgvector_url():
        raise ValueError("pgvector 模式需要配置 RAG_PGVECTOR_URL 或 RAG_DB_URL")
    if not settings.internal_root or not settings.internal_root.is_absolute():
        raise ValueError("请配置独立的绝对数据目录")
    root = settings.internal_root.resolve()
    for other in (project_home(), db_file(settings), settings.kb_root_dir(), settings.data_dir,
                  settings.db_dir, settings.cache_dir, settings.qdrant_path):
        if root.is_relative_to(other.resolve()) or other.resolve().is_relative_to(root):
            raise ValueError("内部数据目录必须独立")
    return root


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Service:
    def __init__(self, settings, root: Path):
        self.settings = settings
        self.root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker = root / ".internal-v1"
        if not marker.exists() and any(root.iterdir()):
            raise ValueError("需要空目录或已有托管卷")
        self.lease = marker.open("a")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.locks = WeakValueDictionary()
        self.guard = threading.Lock()
        self.index = Index(settings, root)
        self.pool = ThreadPoolExecutor(settings.internal_workers)
        self.readers = ThreadPoolExecutor(settings.internal_readers)
        self.recall_pool = ThreadPoolExecutor(
            max_workers=max(4, settings.internal_readers * 2),
            thread_name_prefix="ragbase-recall",
        )
        self.slots = threading.BoundedSemaphore(settings.internal_readers)
        if settings.db_url is not None:
            self.db = Database(
                settings.db_url.get_secret_value(),
                migrations=INTERNAL_MIGRATIONS,
                schema=settings.db_schema,
                scope="internal",
            )
        else:
            self.db = Database(root / "internal.sqlite", migrations=INTERNAL_MIGRATIONS)

        with self.db.transaction() as conn:
            conn.execute(f"UPDATE jobs SET status='failed',error_key='INTERRUPTED',error_reason='进程中断',"
                         f"finished_at=? WHERE {BUSY}", (now(),))
        self.invalid = set()
        for row in self.db.query("SELECT * FROM libraries"):
            physical = row["physical"]
            self.collect(physical)
            if row["deleted"]:
                continue
            active = self.active(physical)
            try:
                if active or row["generation"]:
                    self.index.checked(row, sum(r["chunk_count"] for r in active)).close()
                    if not all((root / physical / r["filename"]).is_file() for r in active):
                        raise RuntimeError("源文件不完整")
            except Exception:
                self.invalid.add(physical)
                logger.error("ws=%s kb=%s result=INDEX_UNAVAILABLE", row["ws"], row["kb"])
        for path in root.glob("stage_*"):
            path.unlink()

    def writer(self, physical):
        with self.guard:
            return self.locks.setdefault(physical, threading.Lock())

    def close(self):
        self.readers.shutdown()
        self.recall_pool.shutdown()
        self.pool.shutdown()
        self.index.close()
        self.db.close()
        self.lease.close()

    def library(self, ws, kb):
        rows = self.db.query("SELECT * FROM libraries WHERE ws=? AND kb=? AND deleted=0", (ws, kb))
        if not rows:
            raise Failure(404, "KB_NOT_FOUND")
        return rows[0]

    def libraries(self, ws, kb_ids):
        """单次批量查询多个知识库，保持输入顺序；任一不存在或已删除抛 KB_NOT_FOUND。"""
        if not kb_ids:
            return []
        placeholders = ",".join("?" for _ in kb_ids)
        rows = self.db.query(
            f"SELECT * FROM libraries WHERE ws=? AND deleted=0 AND kb IN ({placeholders})",
            (ws, *kb_ids),
        )
        by_kb = {row["kb"]: row for row in rows}
        if len(by_kb) != len(set(kb_ids)):
            raise Failure(404, "KB_NOT_FOUND")
        return [by_kb[kb] for kb in kb_ids]

    def describe(self, ws, kb):
        row = self.library(ws, kb)
        docs = self.active(row["physical"])
        rebuilding = self.db.query(f"SELECT 1 FROM jobs WHERE physical=? AND doc_id IS NULL AND {BUSY}",
                                   (row["physical"],))
        status = "error" if row["physical"] in self.invalid or row["cleaning"] else "ready"
        return dict(**json.loads(row["config"]), external_collection_id=row["physical"],
                    status="rebuilding" if rebuilding else status, doc_count=len(docs),
                    chunk_count=sum(d["chunk_count"] for d in docs))

    def write(self, identity, data, action):
        checksum = digest(data)
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM requests WHERE ws=? AND method=? AND path=? AND token=?",
                               identity).fetchone()
            if row:
                if row["digest"] != checksum:
                    raise Failure(409, "IDEMPOTENCY_CONFLICT")
                return json.loads(row["result"])
            result = action(conn)
            conn.execute("INSERT INTO requests VALUES (?,?,?,?,?,?)",
                         (*identity, checksum, json.dumps(result)))
            return result

    def create(self, conn, ws, data):
        kb = data["kb_id"]
        row = conn.execute("SELECT * FROM libraries WHERE ws=? AND kb=?", (ws, kb)).fetchone()
        if row:
            if row["deleted"] or row["original"] != digest(data):
                raise Failure(409, "IDEMPOTENCY_CONFLICT")
        else:
            conn.execute("INSERT INTO libraries(ws,kb,physical,original,config) VALUES (?,?,?,?,?)",
                         (ws, kb, "col_" + uuid4().hex, digest(data), json.dumps(data)))
        return self.describe(ws, kb)

    def patch(self, conn, ws, kb, data):
        row = self.library(ws, kb)
        conn.execute("UPDATE libraries SET config=? WHERE physical=?",
                     (json.dumps(json.loads(row["config"]) | data), row["physical"]))
        return self.describe(ws, kb)

    def active(self, physical):
        return self.db.query("SELECT * FROM jobs WHERE physical=? AND active=1", (physical,))

    def active_many(self, physicals):
        """批量读取多库生效任务的轻量字段，减少联合检索 SQL 往返。"""
        unique = list(dict.fromkeys(physicals))
        if not unique:
            return {}
        placeholders = ",".join("?" for _ in unique)
        rows = self.db.query(
            f"SELECT physical, doc_id, revision, chunk_count FROM jobs "
            f"WHERE active=1 AND physical IN ({placeholders})",
            tuple(unique),
        )
        grouped = {p: [] for p in unique}
        for row in rows:
            grouped[row["physical"]].append(row)
        return grouped

    def collect(self, physical):
        row = self.db.query("SELECT * FROM libraries WHERE physical=?", (physical,))[0]
        sources = self.db.query(f"SELECT filename FROM jobs WHERE physical=? AND (active=1 OR {BUSY})",
                                (physical,))
        self.index.purge(physical, row["generation"], {r[0] for r in sources})

    def job(self, ws, job_id):
        rows = self.db.query("""SELECT j.*,l.kb FROM jobs j JOIN libraries l USING(physical)
                              WHERE l.ws=? AND j.job_id=?""", (ws, job_id))
        if not rows:
            raise Failure(404, "JOB_NOT_FOUND")
        row = rows[0]
        return dict(type="ingest" if row["doc_id"] else "rebuild", kb_id=row["kb"],
                    usage=json.loads(row["usage"]) if row["usage"] else dict(embedding_tokens=None, rerank_requests=None),
                    **{k: row[k] for k in ("job_id", "doc_id", "revision", "status", "created_at",
                                            "finished_at", "error_key", "error_reason")})

    def history(self, physical, doc):
        if self.db.query("SELECT 1 FROM removed WHERE physical=? AND doc_id=?", (physical, doc)):
            return []
        return self.db.query(
            f"SELECT * FROM jobs WHERE physical=? AND doc_id=? ORDER BY {self.db.rowid_column} DESC",
            (physical, doc),
        )

    def document(self, ws, kb, doc, revision=None):
        library = self.library(ws, kb)
        history = self.history(library["physical"], doc)
        attempt = next((r for r in history if revision is None or r["revision"] == revision), None)
        if not attempt:
            raise Failure(404, "DOCUMENT_NOT_FOUND")
        return dict(kb_id=kb, active_revision=next((r["revision"] for r in history if r["active"]), None),
                    status={"running": "indexing", "succeeded": "ready"}.get(attempt["status"], attempt["status"]),
                    **{k: attempt[k] for k in ("doc_id", "doc_name", "revision", "chunk_count", "job_id",
                                               "error_key", "error_reason")})

    def browse(self, ws, kb, doc, page, size):
        revision = self.document(ws, kb, doc)["active_revision"]
        if revision is None:
            return dict(revision=None, total=0, items=[])
        library = self.library(ws, kb)
        if library["cleaning"]:
            raise Failure(409, "KB_BUSY")
        if library["physical"] in self.invalid:
            raise Failure(503, "INDEX_UNAVAILABLE")
        count = sum(r["chunk_count"] for r in self.active(library["physical"]))
        need_bm25 = json.loads(library["config"]).get("retrieval_mode", "hybrid") != "vector"
        with self.index.acquire(library, count, need_bm25=need_bm25) as reader:
            docs, total, _, _ = reader.list_document_chunks(doc, offset=(page - 1) * size, limit=size)
            return dict(revision=revision, total=total, items=[citation(d) for d in docs])

    def preview(self, ws, kb, data):
        text = data.pop("text")
        if not text.strip():
            raise Failure()
        return preview(text, slicing(self.library(ws, kb), data))

    def submit(self, identity, kb, data, trace, stage=None):
        ws = identity[0]
        job_id = "job_" + uuid4().hex
        doc = data.get("doc_id")
        rev = data.get("revision")
        checksum = digest(data)

        def accept(conn):
            row = self.library(ws, kb)
            physical = row["physical"]
            if row["cleaning"]:
                raise Failure(409, "KB_BUSY")
            if doc:
                if physical in self.invalid:
                    raise Failure(503, "INDEX_UNAVAILABLE")
                if conn.execute("SELECT 1 FROM removed WHERE physical=? AND doc_id=?", (physical, doc)).fetchone():
                    raise Failure(409, "REVISION_CONFLICT")
                history = self.history(physical, doc)
                if history:
                    last = history[0]
                    if rev == last["revision"]:
                        if last["digest"] != checksum:
                            raise Failure(409, "REVISION_CONFLICT")
                        if last["status"] != "failed":
                            return self.job(ws, last["job_id"])
                    elif (len(rev), rev) < (len(last["revision"]), last["revision"]):
                        raise Failure(409, "REVISION_CONFLICT")
            if conn.execute(f"SELECT 1 FROM jobs WHERE physical=? AND {BUSY}", (physical,)).fetchone():
                raise Failure(409, "KB_BUSY")
            if conn.execute(f"SELECT count(*) FROM jobs WHERE {BUSY}").fetchone()[0] >= (
                    self.settings.internal_workers + self.settings.internal_queue):
                raise Failure(429, "CAPACITY_EXCEEDED")
            params = slicing(row, {} if doc else data)
            filename = job_id + data["suffix"] if doc else None
            if stage:
                directory = self.root / physical
                directory.mkdir(exist_ok=True)
                stage.replace(directory / filename)
            conn.execute("""INSERT INTO jobs(job_id,physical,doc_id,revision,doc_name,filename,digest,
                         params,status,created_at,trace) VALUES (?,?,?,?,?,?,?,?,'pending',?,?)""",
                         (job_id, physical, doc, rev, data.get("doc_name"), filename, checksum,
                          json.dumps(params), now(), trace))
            return self.job(ws, job_id)

        with self.guard:
            result = self.write(identity, data, accept)
            if result["job_id"] == job_id:
                self.pool.submit(self.execute, ws, kb, job_id)
        return self.job(ws, result["job_id"])

    def execute(self, ws, kb, job_id):
        job = self.db.query("SELECT * FROM jobs WHERE job_id=?", (job_id,))[0]
        physical = job["physical"]
        with self.writer(physical), measure_usage() as usage:
            with self.db.transaction() as conn:
                if not conn.execute("UPDATE jobs SET status='running' WHERE job_id=? AND status='pending'",
                                    (job_id,)).rowcount:
                    return
            failure = ""
            try:
                params = json.loads(job["params"])
                generation, counts = self.index.build(self.library(ws, kb), self.active(physical), params,
                                                      ingest=job if job["doc_id"] else None)
                with self.index.lock, self.db.transaction() as conn:
                    row = self.library(ws, kb)
                    if row["cleaning"] or self.job(ws, job_id)["status"] != "running":
                        raise Failure(409, "INTERRUPTED")
                    config = json.loads(row["config"]) | params
                    conn.execute("UPDATE libraries SET generation=?,config=? WHERE physical=?",
                                 (generation, json.dumps(config), physical))
                    conn.execute("UPDATE jobs SET active=0 WHERE physical=?", (physical,))
                    conn.executemany("UPDATE jobs SET active=1,chunk_count=? WHERE job_id=?",
                                     [(n, j) for j, n in counts.items()])
                    conn.execute("UPDATE jobs SET status='succeeded',finished_at=?,usage=? WHERE job_id=?",
                                 (now(), json.dumps(usage), job_id))
                self.invalid.discard(physical)
            except ParseFailed:
                failure = "PARSE_FAILED"
            except ProviderError:
                failure = "PROVIDER_UNAVAILABLE"
            except Exception:
                failure = "INDEX_FAILED"
            if failure:
                with self.db.transaction() as conn:
                    conn.execute("""UPDATE jobs SET status='failed',finished_at=?,usage=?,error_key=?,error_reason=?
                                  WHERE job_id=? AND status='running'""",
                                 (now(), json.dumps(usage), failure, "文档解析失败" if failure == "PARSE_FAILED" else "索引构建失败", job_id))
            logger.info("trace_id=%s ws=%s kb=%s doc=%s job=%s revision=%s result=%s", job["trace"], ws,
                        kb, job["doc_id"], job_id, job["revision"], failure or "succeeded")
            try:
                with self.guard:
                    self.collect(physical)
            except OSError:
                logger.error("trace_id=%s job=%s result=CLEANUP_FAILED", job["trace"], job_id)

    def _remaining_index(self, row, doc):
        physical = row["physical"]
        active = self.active(physical)
        if physical not in self.invalid:
            if not any(job["doc_id"] == doc for job in active):
                return row["generation"], {}
            try:
                return self.index.build(row, active, {}, remove=doc)
            except UnusableIndex:
                # 运行期间旧代也可能失效，先移除复制到一半的新代。
                self.collect(physical)

        # 墓碑已提交，但旧代的任务仍标记为 active。只能从保留文档的生效修订重建。
        remaining = [job for job in active if job["doc_id"] != doc]
        if not remaining:
            return None, {}
        return self.index.build(row, remaining, slicing(row, {}))

    def _remove_data(self, row, doc):
        physical = row["physical"]
        try:
            generation, counts = self._remaining_index(row, doc) if doc else (None, {})
            with self.db.transaction() as conn:
                conn.execute("UPDATE libraries SET generation=? WHERE physical=?", (generation, physical))
                if doc is None:
                    conn.execute("UPDATE jobs SET active=0 WHERE physical=?", (physical,))
                else:
                    conn.execute("UPDATE jobs SET active=0 WHERE physical=? AND doc_id=?", (physical, doc))
                conn.executemany("UPDATE jobs SET chunk_count=? WHERE job_id=?",
                                 [(count, job) for job, count in counts.items()])
            self.invalid.discard(physical)
        finally:
            # 按已提交指针回收，构建或事务失败时保留原代和恢复所需源文件。
            self.collect(physical)

    def delete(self, identity, kb, doc=None):
        ws = identity[0]
        target = doc or "*"
        with self.index.lock, self.db.transaction() as conn:
            if conn.execute("SELECT 1 FROM requests WHERE ws=? AND method=? AND path=? AND token=?",
                            identity).fetchone():
                return {"deleted": True}
            row = conn.execute("SELECT * FROM libraries WHERE ws=? AND kb=?", (ws, kb)).fetchone()
            if not row or (row["deleted"] and (doc or not row["cleaning"])):
                raise Failure(404, "KB_NOT_FOUND")
            physical = row["physical"]
            # 整库删除可接管文档清理，即使源文件或向量服务不可用。
            if doc and row["cleaning"] and row["cleaning"] != target:
                raise Failure(409, "KB_BUSY")
            if doc and not row["cleaning"]:
                if not self.history(physical, doc):
                    raise Failure(404, "DOCUMENT_NOT_FOUND")
                if conn.execute(f"SELECT 1 FROM jobs WHERE physical=? AND doc_id!=? AND {BUSY}",
                                (physical, doc)).fetchone():
                    raise Failure(409, "KB_BUSY")
                conn.execute("INSERT INTO removed VALUES (?,?)", (physical, doc))
            conn.execute("UPDATE libraries SET cleaning=?,deleted=? WHERE physical=?", (target, int(not doc), physical))
            conn.execute(f"""UPDATE jobs SET status='failed',error_key='INTERRUPTED',error_reason='资源删除',
                          finished_at=? WHERE physical=? AND {BUSY}""", (now(), physical))

        # 墓碑先提交。即使清理进程中断，同一目标重试仍能继续。
        with self.writer(physical):
            row = self.db.query("SELECT * FROM libraries WHERE physical=?", (physical,))[0]
            if row["cleaning"] and row["cleaning"] != target:
                raise Failure(409, "KB_BUSY")
            if row["cleaning"] == target:
                try:
                    self._remove_data(row, doc)
                except Exception as exc:
                    raise Failure(503, "CLEANUP_FAILED") from exc

            def finish(conn):
                conn.execute("UPDATE libraries SET cleaning=NULL WHERE physical=? AND cleaning=?", (physical, target))
                return {"deleted": True}
            return self.write(identity, {}, finish)
