"""PostgreSQL 连接与轻量化 DB-API 适配层（仅在配置 RAG_DB_URL=postgresql://... 时懒加载 psycopg）。

目标：让上层基于 sqlite3 风格编写的 SQL（? 占位符、row["col"] / row[0] 访问、db.query / db.transaction）
无需大面积重写即可直接运行在 PostgreSQL 上，同时支持独立 schema（RAG_DB_SCHEMA）方便与其他服务共用同一库。
"""
from __future__ import annotations

import queue
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit, urlunsplit


class DatabaseIntegrityError(sqlite3.IntegrityError):
    """统一的唯一约束 / 外键冲突异常（继承 sqlite3.IntegrityError 以兼容既有捕获逻辑）。"""


def is_postgres_url(target: Any) -> bool:
    if not isinstance(target, str):
        return False
    lower = target.strip().lower()
    return lower.startswith("postgresql://") or lower.startswith("postgres://")


def mask_dsn(dsn: str) -> str:
    """脱敏 PostgreSQL DSN 中的密码，便于安全输出到日志或错误提示。"""
    try:
        parts = urlsplit(dsn)
        if not parts.password:
            return dsn
        user = parts.username or ""
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        netloc = f"{user}:***@{host}{port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return "postgresql://***"


def convert_placeholders(sql: str) -> str:
    """将单引号字符串字面量之外的 SQLite `?` 占位符转换为 psycopg 的 `%s`，并转义字面 `%`。"""
    out: list[str] = []
    in_single = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif not in_single and ch == "?":
            out.append("%s")
        elif ch == "%":
            out.append("%%")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


class PgRow(dict):
    """兼容 sqlite3.Row：同时支持列名访问 row['col'] 与位置下标访问 row[0]。"""

    def __init__(self, columns: list[str], values: tuple[Any, ...]):
        super().__init__(zip(columns, values))
        self._values = values

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def _pg_row_factory(cursor):
    columns = [desc.name for desc in cursor.description] if cursor.description else []

    def make_row(values):
        return PgRow(columns, values)

    return make_row


def _import_psycopg():
    try:
        import psycopg
        from psycopg import errors as pg_errors
        from psycopg.pq import TransactionStatus

        return psycopg, pg_errors, TransactionStatus
    except ImportError as exc:
        raise RuntimeError(
            "未安装 PostgreSQL 驱动 psycopg。请安装可选依赖：uv sync --extra postgres（或完整版 --extra full）"
        ) from exc


def connect_raw_postgres(
    dsn: str,
    *,
    schema: str | None = None,
    autocommit: bool = True,
    dict_rows: bool = False,
):
    """打开一条原生 psycopg 连接；若指定 schema 则自动创建并设置 search_path（保留 public 以访问 pgvector）。"""
    psycopg, _, _ = _import_psycopg()
    kwargs: dict[str, Any] = {"autocommit": autocommit}
    if dict_rows:
        from psycopg.rows import dict_row

        kwargs["row_factory"] = dict_row
    conn = psycopg.connect(dsn, **kwargs)
    try:
        if schema:
            # schema 已在 Settings 中严格校验为 [A-Za-z_][A-Za-z0-9_]*
            with conn.cursor() as cur:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                cur.execute(f'SET search_path TO "{schema}", public')
            if not autocommit:
                conn.commit()
    except BaseException:
        conn.close()
        raise
    return conn


class PgCursorWrapper:
    def __init__(self, cursor):
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> PgRow | None:
        return self._cursor.fetchone()

    def fetchall(self) -> list[PgRow]:
        return self._cursor.fetchall()


class PgConnectionWrapper:
    """将原生 psycopg.Connection 包装成与 sqlite3.Connection 兼容的最小接口。"""

    def __init__(self, raw_conn):
        _, self._pg_errors, self._tx_status = _import_psycopg()
        self._conn = raw_conn

    @property
    def in_transaction(self) -> bool:
        return self._conn.info.transaction_status == self._tx_status.INTRANS

    def _prepare(self, sql: str, params):
        if params:
            return convert_placeholders(sql), params
        return sql, None

    def execute(self, sql: str, params: tuple | list = ()) -> PgCursorWrapper:
        prepared, bound = self._prepare(sql, params)
        cur = self._conn.cursor(row_factory=_pg_row_factory)
        try:
            cur.execute(prepared, bound)
        except self._pg_errors.IntegrityError as exc:
            raise DatabaseIntegrityError(str(exc)) from exc
        return PgCursorWrapper(cur)

    def executemany(self, sql: str, seq_of_params) -> PgCursorWrapper:
        prepared = convert_placeholders(sql)
        cur = self._conn.cursor(row_factory=_pg_row_factory)
        try:
            cur.executemany(prepared, seq_of_params)
        except self._pg_errors.IntegrityError as exc:
            raise DatabaseIntegrityError(str(exc)) from exc
        return PgCursorWrapper(cur)

    def close(self) -> None:
        self._conn.close()


class PgConnectionPool:
    """零外部依赖的线程安全 PostgreSQL 连接池（并发借还 + 自动剔除断连）。"""

    def __init__(self, factory, *, max_size: int = 16):
        self._factory = factory
        self._max_size = max(1, max_size)
        self._sem = threading.BoundedSemaphore(self._max_size)
        self._idle: queue.LifoQueue = queue.LifoQueue()
        self._lock = threading.Lock()
        self._closed = False

    @staticmethod
    def _is_broken(conn) -> bool:
        if getattr(conn, "closed", False) or getattr(conn, "broken", False):
            return True
        raw = getattr(conn, "_conn", None)
        if raw is not None and (getattr(raw, "closed", False) or getattr(raw, "broken", False)):
            return True
        return False

    @contextmanager
    def acquire(self):
        self._sem.acquire()
        conn = None
        discard = False
        try:
            while True:
                try:
                    candidate = self._idle.get_nowait()
                except queue.Empty:
                    break
                if self._is_broken(candidate):
                    try:
                        candidate.close()
                    except Exception:
                        pass
                    continue
                conn = candidate
                break
            if conn is None:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("PostgreSQL 连接池已关闭")
                conn = self._factory()
            try:
                yield conn
            except BaseException:
                if self._is_broken(conn):
                    discard = True
                raise
        finally:
            if conn is not None:
                with self._lock:
                    should_close = discard or self._closed or self._is_broken(conn)
                    if not should_close:
                        self._idle.put(conn)
                if should_close:
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._sem.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = []
            while True:
                try:
                    conns.append(self._idle.get_nowait())
                except queue.Empty:
                    break
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
