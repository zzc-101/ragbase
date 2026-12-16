"""数据库核心层：同时支持内置 SQLite（默认）与远程 PostgreSQL（配置 RAG_DB_URL=postgresql://...）。

- SQLite 模式：单主连接 + 进程内可重入锁串行化 + WAL + BEGIN IMMEDIATE；":memory:" 表示内存库。
- PostgreSQL 模式：通过 PgConnectionWrapper 兼容 `?` 占位符与列名/下标双访问，支持独立 schema（RAG_DB_SCHEMA），
  自动执行带咨询锁保护的幂等迁移。
- 任何打不开 / 文件损坏 / 连接失败 / 版本过新的情况都抛 DatabaseError（中文说明）。
"""
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ragbase.config import Settings, db_file, eval_questions_file, get_settings
from ragbase.db.migrations import (
    INTERNAL_MIGRATIONS,
    MIGRATIONS,
    PG_INTERNAL_MIGRATIONS,
    PG_MIGRATIONS,
    current_version_postgres,
    migrate,
    migrate_postgres,
)
from ragbase.db.postgres import (
    DatabaseIntegrityError,
    PgConnectionPool,
    PgConnectionWrapper,
    connect_raw_postgres,
    is_postgres_url,
    mask_dsn,
)

MEMORY = ":memory:"
BUSY_TIMEOUT_MS = 5000


class DatabaseError(RuntimeError):
    """数据库打不开 / 连接失败 / 文件损坏 / 版本过新等问题；消息是给用户看的中文说明。"""


def _connect_sqlite(target: str, memory: bool, **kwargs) -> sqlite3.Connection:
    conn = sqlite3.connect(target, check_same_thread=False, timeout=BUSY_TIMEOUT_MS / 1000, **kwargs)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA foreign_keys=ON")
        if not memory:
            conn.execute("PRAGMA journal_mode=WAL")  # 首次访问文件时才会真正读它：损坏的文件会在这里报错
    except BaseException:
        conn.close()
        raise
    return conn


class Database:
    def __init__(
        self,
        path: Path | str,
        *,
        migrations=MIGRATIONS,
        pg_migrations=None,
        schema: str | None = None,
        scope: str | None = None,
    ):
        self._lock = threading.RLock()
        self._closed = False
        self.schema = schema
        self.is_postgres = is_postgres_url(path)
        self.rowid_column = "seq" if self.is_postgres else "rowid"

        self._pool: PgConnectionPool | None = None
        if self.is_postgres:
            self._memory = False
            self.dsn = str(path).strip()
            self.path: Path | str = mask_dsn(self.dsn)
            active_migrations = (
                pg_migrations
                if pg_migrations is not None
                else (PG_INTERNAL_MIGRATIONS if migrations is INTERNAL_MIGRATIONS else PG_MIGRATIONS)
            )
            self._scope = scope or ("internal" if active_migrations is PG_INTERNAL_MIGRATIONS else "standalone")
            self._pool = PgConnectionPool(
                lambda: PgConnectionWrapper(connect_raw_postgres(self.dsn, schema=schema, autocommit=True)),
                max_size=16,
            )
            self._conn = None
            try:
                with self._pool.acquire() as conn:
                    try:
                        version = migrate_postgres(conn, active_migrations, scope=self._scope)
                    except Exception as exc:
                        raise DatabaseError(self._describe("PostgreSQL 数据库迁移失败", exc)) from exc
            except DatabaseError:
                self._pool.close()
                raise
            except Exception as exc:
                self._pool.close()
                raise DatabaseError(self._describe("无法连接 PostgreSQL 数据库", exc)) from exc
            if version > len(active_migrations):
                self._pool.close()
                raise DatabaseError(
                    f"数据库 {self.path} 的版本（{version}）比当前程序支持的（{len(active_migrations)}）更新："
                    "请升级 ragbase，不要用旧版本打开新版本的数据库"
                )
            return

        # ---- 本地 SQLite 模式 ----------------------------------------------------------------
        self._memory = str(path) == MEMORY
        self.dsn = None
        self._scope = scope or ("internal" if migrations is INTERNAL_MIGRATIONS else "standalone")
        self.path = MEMORY if self._memory else Path(path)
        try:
            # isolation_level=None：自动提交模式，事务由 transaction() 手动 BEGIN / COMMIT
            self._conn = _connect_sqlite(MEMORY if self._memory else str(self.path), self._memory, isolation_level=None)
        except sqlite3.Error as exc:
            raise DatabaseError(self._describe("无法打开数据库", exc)) from exc
        try:
            version = migrate(self._conn, migrations)
        except sqlite3.Error as exc:
            self._conn.close()
            raise DatabaseError(self._describe("数据库迁移失败", exc)) from exc
        except BaseException:
            self._conn.close()
            raise
        if version > len(migrations):
            self._conn.close()
            raise DatabaseError(
                f"数据库 {self.path} 的版本（{version}）比当前程序支持的（{len(migrations)}）更新："
                "请升级 ragbase，不要用旧版本打开新版本的数据库"
            )

    def _describe(self, action: str, exc: Exception) -> str:
        if self.is_postgres:
            return f"{action}（{self.path}）：{exc}。请检查 RAG_DB_URL、网络连通性及账户权限"
        hint = "请检查目录权限、磁盘空间；若文件已损坏，可备份后删除它（会丢失会话与体检记录），重启后自动重建"
        return f"{action}（{self.path}）：{exc}。{hint}"

    # ---------------------------------------------------------------- 读写

    def query(self, sql: str, params: tuple | dict = ()) -> list:
        """执行一条语句并返回全部行（PG 模式并发复用连接池，SQLite 串行）。写入请用 transaction()。"""
        if self._pool is not None:
            with self._pool.acquire() as conn:
                return conn.execute(sql, params).fetchall()
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    @contextmanager
    def transaction(self) -> Iterator:
        """写事务：SQLite 用 BEGIN IMMEDIATE（串行），PostgreSQL 用连接池并发 BEGIN；异常自动回滚。"""
        if self._pool is not None:
            with self._pool.acquire() as conn:
                conn.execute("BEGIN")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            return
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    # ---------------------------------------------------------------- 元数据与版本

    def meta_get(self, key: str) -> str | None:
        rows = self.query("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else None

    def meta_set(self, conn, key: str, value: str) -> None:
        """在调用方的事务里写一条元数据：with db.transaction() as conn: db.meta_set(conn, k, v)。"""
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def schema_version(self) -> int:
        if self._pool is not None:
            with self._pool.acquire() as conn:
                return current_version_postgres(conn, self._scope)
        return self.query("PRAGMA user_version")[0][0]

    # ---------------------------------------------------------------- 其它连接与关闭

    def new_connection(self):
        """给 LangGraph checkpointer 使用的独立连接：SQLite 返回 sqlite3.Connection，PostgreSQL 返回 psycopg.Connection。"""
        if self._memory:
            raise DatabaseError("内存数据库不支持再开新连接（命令行 chat 用 InMemorySaver，不需要它）")
        if self.is_postgres:
            try:
                return connect_raw_postgres(self.dsn, schema=self.schema, autocommit=True, dict_rows=True)
            except Exception as exc:
                raise DatabaseError(self._describe("无法打开 PostgreSQL 独立连接", exc)) from exc
        try:
            return _connect_sqlite(str(self.path), False)
        except sqlite3.Error as exc:
            raise DatabaseError(self._describe("无法打开数据库连接", exc)) from exc

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._pool is not None:
                    self._pool.close()
                elif self._conn is not None:
                    self._conn.close()


def open_database(settings: Settings | None = None) -> Database:
    """按配置打开数据库：配置了 RAG_DB_URL 时连 PostgreSQL，否则打开本地 SQLite。

    打开后会做一次“首次导入”：库里没有导入标记、题集表为空且 RAG_HOME/eval_questions.json 存在时，把它导入题集表（只做一次）。
    """
    settings = settings or get_settings()
    if settings.db_url is not None:
        db = Database(settings.db_url.get_secret_value(), schema=settings.db_schema)
    else:
        path = db_file(settings)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(
                f"无法创建数据库目录 {path.parent}：{exc}。请检查目录权限，或用 RAG_DB_PATH 指向可写位置"
            ) from exc
        db = Database(path)
    try:
        # 函数内导入：evaluation 包不能在 db 模块加载时被拉进来（避免循环导入，也保持 db 层轻量）
        from ragbase.evaluation.questions import ensure_initial_import

        ensure_initial_import(db, eval_questions_file())
    except (sqlite3.Error, DatabaseIntegrityError) as exc:
        db.close()
        raise DatabaseError(db._describe("题集首次导入失败", exc)) from exc
    except BaseException:
        db.close()
        raise
    return db
