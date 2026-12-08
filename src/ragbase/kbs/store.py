"""知识库元信息的 SQLite 存储与校验。"""
from __future__ import annotations

import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from ragbase.db.core import Database
from ragbase.ingest.splitter import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

DEFAULT_KB_ID = "default"
KB_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
CHUNK_SIZE_MIN = 100
CHUNK_SIZE_MAX = 2000
RERANK_K_MIN = 1
RERANK_K_MAX = 20
SYSTEM_PROMPT_MAX_CHARS = 4000
VALID_RETRIEVAL_MODES = ("hybrid", "vector", "bm25")
VALID_STATUSES = ("ready", "rebuilding", "error")


class KBValidationError(ValueError):
    """知识库参数不合法（对应 HTTP 400 / 422）。"""


class KBNotFoundError(KeyError):
    """指定的知识库不存在（对应 HTTP 404）。"""

    def __init__(self, kb_id: str):
        super().__init__(f"知识库不存在：{kb_id}")
        self.kb_id = kb_id


class KBConflictError(RuntimeError):
    """知识库状态冲突（如名称重复、删除最后一个库、正在重建等，对应 HTTP 409）。"""


@dataclass(frozen=True)
class KnowledgeBase:
    id: str
    name: str
    description: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    retrieval_mode: str | None
    rerank_k: int | None
    min_score: float | None
    context_min_score: float | None
    system_prompt: str | None
    status: str
    last_error: str | None
    created_at: str
    updated_at: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_kb_id(kb_id: str) -> str:
    value = (kb_id or "").strip().lower()
    if not KB_ID_PATTERN.fullmatch(value):
        raise KBValidationError("知识库 ID 只能包含小写字母、数字、- 和 _，以字母或数字开头，长度 1~32")
    return value


def validate_name(name: str) -> str:
    value = (name or "").strip()
    if not value or len(value) > 64:
        raise KBValidationError("知识库名称不能为空且不超过 64 字")
    return value


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise KBValidationError("chunk_size 必须是整数")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise KBValidationError("chunk_overlap 必须是整数")
    if not (CHUNK_SIZE_MIN <= chunk_size <= CHUNK_SIZE_MAX):
        raise KBValidationError(f"chunk_size 必须在 {CHUNK_SIZE_MIN} ~ {CHUNK_SIZE_MAX} 之间")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise KBValidationError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")
    return chunk_size, chunk_overlap


def validate_optional_score(value: float | None, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0):
        raise KBValidationError(f"{field} 必须在 0 ~ 1 之间")
    return float(value)


def validate_optional_mode(value: str | None) -> str | None:
    if value is None:
        return None
    clean = str(value).strip().lower()
    if not clean:
        return None
    if clean not in VALID_RETRIEVAL_MODES:
        raise KBValidationError(f"retrieval_mode 必须是 {VALID_RETRIEVAL_MODES} 之一")
    return clean


def validate_optional_rerank_k(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (RERANK_K_MIN <= value <= RERANK_K_MAX):
        raise KBValidationError(f"rerank_k 必须是 {RERANK_K_MIN} ~ {RERANK_K_MAX} 之间的整数")
    return value


def validate_optional_prompt(value: str | None) -> str | None:
    if value is None:
        return None
    clean = str(value).strip()
    if not clean:
        return None
    if len(clean) > SYSTEM_PROMPT_MAX_CHARS:
        raise KBValidationError(f"system_prompt 不能超过 {SYSTEM_PROMPT_MAX_CHARS} 字")
    return clean


def _row_to_kb(row: sqlite3.Row) -> KnowledgeBase:
    keys = row.keys()
    return KnowledgeBase(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        collection=row["collection"],
        chunk_size=row["chunk_size"],
        chunk_overlap=row["chunk_overlap"],
        retrieval_mode=row["retrieval_mode"] if "retrieval_mode" in keys else None,
        rerank_k=row["rerank_k"] if "rerank_k" in keys else None,
        min_score=row["min_score"],
        context_min_score=row["context_min_score"],
        system_prompt=row["system_prompt"] if "system_prompt" in keys else None,
        status=row["status"],
        last_error=row["last_error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class KBStore:
    """knowledge_bases 表的读写与关联清理。"""

    def __init__(self, db: Database):
        self._db = db

    def list(self) -> list[KnowledgeBase]:
        rows = self._db.query(
            "SELECT * FROM knowledge_bases ORDER BY CASE WHEN id = 'default' THEN 0 ELSE 1 END, created_at ASC, id ASC"
        )
        return [_row_to_kb(row) for row in rows]

    def get(self, kb_id: str) -> KnowledgeBase | None:
        rows = self._db.query("SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,))
        return _row_to_kb(rows[0]) if rows else None

    def require(self, kb_id: str) -> KnowledgeBase:
        kb = self.get(kb_id)
        if kb is None:
            raise KBNotFoundError(kb_id)
        return kb

    def resolve(self, kb_id: str | None) -> KnowledgeBase:
        """解析 kb 参数：显式指定则校验存在性（否则 404）；未指定时若只有一个库则用它，多个库则报 KBValidationError。"""
        if kb_id is not None and kb_id.strip():
            return self.require(kb_id.strip())
        all_kbs = self.list()
        if len(all_kbs) == 1:
            return all_kbs[0]
        if not all_kbs:
            raise KBNotFoundError(DEFAULT_KB_ID)
        choices = [kb.id for kb in all_kbs]
        raise KBValidationError(f"当前有多个知识库，请指定 kb 参数；可选：{choices}")

    def create(
        self,
        *,
        name: str,
        kb_id: str | None = None,
        description: str = "",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        retrieval_mode: str | None = None,
        rerank_k: int | None = None,
        min_score: float | None = None,
        context_min_score: float | None = None,
        system_prompt: str | None = None,
    ) -> KnowledgeBase:
        clean_name = validate_name(name)
        clean_desc = (description or "").strip()[:500]
        size, overlap = validate_chunk_params(chunk_size, chunk_overlap)
        mode = validate_optional_mode(retrieval_mode)
        top_k = validate_optional_rerank_k(rerank_k)
        min_s = validate_optional_score(min_score, "min_score")
        ctx_s = validate_optional_score(context_min_score, "context_min_score")
        prompt = validate_optional_prompt(system_prompt)
        final_id = validate_kb_id(kb_id) if kb_id else f"kb-{secrets.token_hex(4)}"
        collection = f"kb_{final_id.replace('-', '_')}"
        now = _now_iso()
        try:
            with self._db.transaction() as conn:
                conn.execute(
                    "INSERT INTO knowledge_bases "
                    "(id, name, description, collection, chunk_size, chunk_overlap, retrieval_mode, rerank_k, "
                    "min_score, context_min_score, system_prompt, status, last_error, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?, ?)",
                    (final_id, clean_name, clean_desc, collection, size, overlap, mode, top_k, min_s, ctx_s, prompt, now, now),
                )
        except sqlite3.IntegrityError as exc:
            msg = str(exc).lower()
            if "name" in msg:
                raise KBConflictError(f"知识库名称已存在：{clean_name}") from exc
            raise KBConflictError(f"知识库 ID 已存在：{final_id}") from exc
        return self.require(final_id)

    def update(
        self,
        kb_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        retrieval_mode: str | None = None,
        rerank_k: int | None = None,
        min_score: float | None = None,
        context_min_score: float | None = None,
        system_prompt: str | None = None,
        clear_retrieval_mode: bool = False,
        clear_rerank_k: bool = False,
        clear_min_score: bool = False,
        clear_context_min_score: bool = False,
        clear_system_prompt: bool = False,
    ) -> tuple[KnowledgeBase, bool]:
        """更新知识库信息；返回 (更新后的 KnowledgeBase, rebuild_required)。"""
        current = self.require(kb_id)
        new_name = validate_name(name) if name is not None else current.name
        new_desc = description.strip()[:500] if description is not None else current.description
        new_size = chunk_size if chunk_size is not None else current.chunk_size
        new_overlap = chunk_overlap if chunk_overlap is not None else current.chunk_overlap
        new_size, new_overlap = validate_chunk_params(new_size, new_overlap)
        new_mode = None if clear_retrieval_mode else (
            validate_optional_mode(retrieval_mode) if retrieval_mode is not None else current.retrieval_mode
        )
        new_top_k = None if clear_rerank_k else (
            validate_optional_rerank_k(rerank_k) if rerank_k is not None else current.rerank_k
        )
        new_min = None if clear_min_score else (
            validate_optional_score(min_score, "min_score") if min_score is not None else current.min_score
        )
        new_ctx = None if clear_context_min_score else (
            validate_optional_score(context_min_score, "context_min_score")
            if context_min_score is not None
            else current.context_min_score
        )
        new_prompt = None if clear_system_prompt else (
            validate_optional_prompt(system_prompt) if system_prompt is not None else current.system_prompt
        )
        rebuild_required = (new_size != current.chunk_size) or (new_overlap != current.chunk_overlap)
        now = _now_iso()
        try:
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE knowledge_bases SET name=?, description=?, chunk_size=?, chunk_overlap=?, "
                    "retrieval_mode=?, rerank_k=?, min_score=?, context_min_score=?, system_prompt=?, updated_at=? WHERE id=?",
                    (new_name, new_desc, new_size, new_overlap, new_mode, new_top_k, new_min, new_ctx, new_prompt, now, kb_id),
                )
        except sqlite3.IntegrityError as exc:
            raise KBConflictError(f"知识库名称已存在：{new_name}") from exc
        return self.require(kb_id), rebuild_required

    def set_status(self, kb_id: str, status: str, last_error: str | None = None) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"无效的知识库状态：{status!r}")
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE knowledge_bases SET status=?, last_error=?, updated_at=? WHERE id=?",
                (status, last_error, _now_iso(), kb_id),
            )

    def reset_stale_rebuilding(self) -> int:
        """服务启动时将上次异常中断遗留的 rebuilding 状态置为 error，避免库永久不可用。"""
        with self._db.transaction() as conn:
            cur = conn.execute(
                "UPDATE knowledge_bases SET status='error', last_error='上次重建未完成，请重试', updated_at=? "
                "WHERE status='rebuilding'",
                (_now_iso(),),
            )
            return cur.rowcount

    def session_ids(self, kb_id: str) -> list[str]:
        rows = self._db.query("SELECT session_id FROM chat_sessions WHERE kb_id = ?", (kb_id,))
        return [row["session_id"] for row in rows]

    def delete_kb_and_data(self, kb_id: str) -> bool:
        """在一个事务内删除知识库行及其关联会话、引用、题集与体检报告；若为最后一个库则拒绝。"""
        with self._db.transaction() as conn:
            total = conn.execute("SELECT COUNT(*) FROM knowledge_bases").fetchone()[0]
            if total <= 1:
                raise KBConflictError("不能删除最后一个知识库")
            row = conn.execute("SELECT 1 FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
            if row is None:
                return False
            conn.execute(
                "DELETE FROM chat_citations WHERE session_id IN (SELECT session_id FROM chat_sessions WHERE kb_id = ?)",
                (kb_id,),
            )
            conn.execute("DELETE FROM chat_sessions WHERE kb_id = ?", (kb_id,))
            conn.execute("DELETE FROM eval_questions WHERE kb_id = ?", (kb_id,))
            conn.execute("DELETE FROM diagnose_reports WHERE kb_id = ?", (kb_id,))
            conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))
            return True
