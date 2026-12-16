"""表结构版本与迁移。

- 版本号存在 SQLite 的 `PRAGMA user_version` 里：0 表示全新（或没有任何迁移）的库。
- MIGRATIONS 是按顺序排列的迁移函数，第 i 个（从 0 数）把版本从 i 升到 i+1；只增不改，已发布的迁移不要再动，要改表结构就追加新的迁移。
- 每个迁移各自在一个事务（BEGIN IMMEDIATE）里执行，迁移与版本号的更新一起提交：中途失败整个迁移回滚，版本号不变，下次启动从这一步继续。
- 迁移函数只能用 `conn.execute(...)`，不要用 `executescript`（它会隐式提交，破坏事务）。
- LangGraph checkpointer 的表由它自己的 `setup()` 管理，不在这里。
"""
import sqlite3
from collections.abc import Callable


def _migration_1_meta(conn: sqlite3.Connection) -> None:
    """键值元数据表：存“某次一次性导入是否做过”之类的标记。"""
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")


def _migration_2_chat(conn: sqlite3.Connection) -> None:
    """对话会话：会话摘要表 + 会话级引用编号表（checkpointer 的表由 LangGraph 自己建，不在这里）。

    committed_citations 是“已提交编号”：该会话最后一个完整轮次之后引用表里的最大编号，崩溃恢复时据此清掉半截轮次多登记的引用行。
    chat_citations.document 是 JSON：{"page_content": …, "metadata": {…}}。
    """
    conn.execute(
        "CREATE TABLE chat_sessions ("
        "session_id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
        "message_count INTEGER NOT NULL, committed_citations INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("CREATE INDEX idx_chat_sessions_updated ON chat_sessions (updated_at DESC)")
    conn.execute(
        "CREATE TABLE chat_citations ("
        "session_id TEXT NOT NULL, number INTEGER NOT NULL, chunk_key TEXT NOT NULL, document TEXT NOT NULL, "
        "PRIMARY KEY (session_id, number), UNIQUE (session_id, chunk_key))"
    )


def _migration_3_diagnose(conn: sqlite3.Connection) -> None:
    """评测题集 + 体检报告历史。

    eval_questions.reference 可空：空时这题只计耗时、不计召回率（ragbase eval 会跳过它）。
    diagnose_reports 的 params / summary / recommendations / records / extra 都是 JSON 文本，内容取自 build_report 的对应部分；
    extra 存 question_ids、question_digest、concurrent_chat_requests、warmup_question。
    """
    conn.execute(
        "CREATE TABLE eval_questions ("
        "id INTEGER PRIMARY KEY, question TEXT NOT NULL, reference TEXT, difficulty TEXT, type TEXT, source_topic TEXT, "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE diagnose_reports ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, origin TEXT NOT NULL CHECK(origin IN ('cli','web')), "
        "mode TEXT NOT NULL, question_count INTEGER NOT NULL, params TEXT NOT NULL, summary TEXT NOT NULL, "
        "recommendations TEXT NOT NULL, records TEXT NOT NULL, extra TEXT NOT NULL)"
    )


def _migration_4_knowledge_bases(conn: sqlite3.Connection) -> None:
    """多知识库与库级切片参数：新增 knowledge_bases 表，并在会话、题集、体检报告上增加 kb_id 列。"""
    conn.execute(
        "CREATE TABLE knowledge_bases ("
        "id TEXT PRIMARY KEY, "
        "name TEXT NOT NULL UNIQUE, "
        "description TEXT NOT NULL DEFAULT '', "
        "collection TEXT NOT NULL, "
        "chunk_size INTEGER NOT NULL DEFAULT 500, "
        "chunk_overlap INTEGER NOT NULL DEFAULT 50, "
        "min_score REAL, "
        "context_min_score REAL, "
        "status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('ready', 'rebuilding', 'error')), "
        "last_error TEXT, "
        "created_at TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO knowledge_bases "
        "(id, name, description, collection, chunk_size, chunk_overlap, status, created_at, updated_at) "
        "VALUES ('default', '默认知识库', '', 'rag', 500, 50, 'ready', datetime('now'), datetime('now'))"
    )
    conn.execute("ALTER TABLE chat_sessions ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("ALTER TABLE eval_questions ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("ALTER TABLE diagnose_reports ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("CREATE INDEX idx_chat_sessions_kb ON chat_sessions (kb_id, updated_at DESC)")
    conn.execute("CREATE INDEX idx_eval_questions_kb ON eval_questions (kb_id)")
    conn.execute("CREATE INDEX idx_diagnose_reports_kb ON diagnose_reports (kb_id, created_at DESC)")


def _migration_5_kb_retrieval_and_prompt(conn: sqlite3.Connection) -> None:
    """库级检索参数（检索模式、精排返回数）与自定义对话系统提示词（NULL 表示沿用全局/默认模板）。"""
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN retrieval_mode TEXT")
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN rerank_k INTEGER")
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN system_prompt TEXT")


def _migration_6_llm_models(conn: sqlite3.Connection) -> None:
    """系统级多对话模型配置表（支持在系统配置页管理多个 OpenAI 兼容模型并在对话页切换）。"""
    conn.execute(
        """
        CREATE TABLE llm_models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            protocol TEXT NOT NULL DEFAULT 'openai',
            base_url TEXT NOT NULL,
            api_key TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature REAL,
            max_tokens INTEGER,
            timeout REAL,
            is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [
    _migration_1_meta,
    _migration_2_chat,
    _migration_3_diagnose,
    _migration_4_knowledge_bases,
    _migration_5_kb_retrieval_and_prompt,
    _migration_6_llm_models,
]


def current_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def migrate(conn: sqlite3.Connection, migrations=MIGRATIONS) -> int:
    """把数据库迁移到最新版本，返回迁移后的版本号。

    已经是最新（或更新，比如被新版本程序升级过）时什么也不做。多个进程同时启动时，靠 BEGIN IMMEDIATE 串行，
    拿到写锁后重新读取版本号，已经被别的进程升过的步骤会跳过。
    """
    previous = conn.isolation_level
    conn.isolation_level = None  # 事务完全由本函数手动管理
    try:
        for index, step in enumerate(migrations):
            if current_version(conn) > index:
                continue  # 快速路径：这一步早就做过
            conn.execute("BEGIN IMMEDIATE")
            try:
                if current_version(conn) > index:  # 拿到锁后再确认一次（别的进程可能刚升过）
                    conn.execute("ROLLBACK")
                    continue
                step(conn)
                conn.execute(f"PRAGMA user_version = {index + 1}")  # PRAGMA 不支持参数绑定；index 是我们自己的整数
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        return current_version(conn)
    finally:
        conn.isolation_level = previous


def _internal_1_catalog(conn: sqlite3.Connection) -> None:
    """独立数据库，绝不运行独立版的默认库初始化。"""
    conn.execute("""CREATE TABLE libraries (
        ws TEXT, kb TEXT, physical TEXT NOT NULL UNIQUE, original TEXT NOT NULL,
        config TEXT NOT NULL, generation TEXT, deleted INTEGER DEFAULT 0,
        PRIMARY KEY(ws,kb))""")
    conn.execute("""CREATE TABLE requests (
        ws TEXT, method TEXT, path TEXT, token TEXT, digest TEXT, result TEXT,
        PRIMARY KEY(ws,method,path,token))""")


def _internal_2_jobs(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE libraries ADD COLUMN cleaning TEXT")
    conn.execute("""CREATE TABLE jobs (
        job_id TEXT PRIMARY KEY, physical TEXT REFERENCES libraries(physical),
        doc_id TEXT, revision TEXT, doc_name TEXT, filename TEXT, digest TEXT,
        params TEXT, status TEXT, created_at TEXT, finished_at TEXT,
        error_key TEXT DEFAULT '', error_reason TEXT DEFAULT '', trace TEXT,
        active INTEGER DEFAULT 0, chunk_count INTEGER DEFAULT 0, usage TEXT)""")
    conn.execute("CREATE INDEX by_document ON jobs(physical,doc_id,revision)")
    conn.execute("CREATE INDEX by_status ON jobs(status,physical)")
    conn.execute("CREATE UNIQUE INDEX one_active ON jobs(physical,doc_id) WHERE active=1")
    conn.execute("CREATE TABLE removed (physical TEXT, doc_id TEXT, PRIMARY KEY(physical,doc_id))")


INTERNAL_MIGRATIONS = [_internal_1_catalog, _internal_2_jobs]


# ---------------------------------------------------------------- PostgreSQL 迁移（与 SQLite 表结构一一对应）

def _pg_migration_1_meta(conn) -> None:
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")


def _pg_migration_2_chat(conn) -> None:
    conn.execute(
        "CREATE TABLE chat_sessions ("
        "session_id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, "
        "updated_at DOUBLE PRECISION NOT NULL, message_count INTEGER NOT NULL, "
        "committed_citations INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("CREATE INDEX idx_chat_sessions_updated ON chat_sessions (updated_at DESC)")
    conn.execute(
        "CREATE TABLE chat_citations ("
        "session_id TEXT NOT NULL, number INTEGER NOT NULL, chunk_key TEXT NOT NULL, document TEXT NOT NULL, "
        "PRIMARY KEY (session_id, number), UNIQUE (session_id, chunk_key))"
    )


def _pg_migration_3_diagnose(conn) -> None:
    conn.execute(
        "CREATE TABLE eval_questions ("
        "id INTEGER PRIMARY KEY, question TEXT NOT NULL, reference TEXT, difficulty TEXT, type TEXT, source_topic TEXT, "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE diagnose_reports ("
        "id BIGSERIAL PRIMARY KEY, created_at TEXT NOT NULL, origin TEXT NOT NULL CHECK(origin IN ('cli','web')), "
        "mode TEXT NOT NULL, question_count INTEGER NOT NULL, params TEXT NOT NULL, summary TEXT NOT NULL, "
        "recommendations TEXT NOT NULL, records TEXT NOT NULL, extra TEXT NOT NULL)"
    )


def _pg_migration_4_knowledge_bases(conn) -> None:
    conn.execute(
        "CREATE TABLE knowledge_bases ("
        "id TEXT PRIMARY KEY, "
        "name TEXT NOT NULL UNIQUE, "
        "description TEXT NOT NULL DEFAULT '', "
        "collection TEXT NOT NULL, "
        "chunk_size INTEGER NOT NULL DEFAULT 500, "
        "chunk_overlap INTEGER NOT NULL DEFAULT 50, "
        "min_score DOUBLE PRECISION, "
        "context_min_score DOUBLE PRECISION, "
        "status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('ready', 'rebuilding', 'error')), "
        "last_error TEXT, "
        "created_at TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO knowledge_bases "
        "(id, name, description, collection, chunk_size, chunk_overlap, status, created_at, updated_at) "
        "VALUES ('default', '默认知识库', '', 'rag', 500, 50, 'ready', "
        "to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'), "
        "to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))"
    )
    conn.execute("ALTER TABLE chat_sessions ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("ALTER TABLE eval_questions ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("ALTER TABLE diagnose_reports ADD COLUMN kb_id TEXT NOT NULL DEFAULT 'default'")
    conn.execute("CREATE INDEX idx_chat_sessions_kb ON chat_sessions (kb_id, updated_at DESC)")
    conn.execute("CREATE INDEX idx_eval_questions_kb ON eval_questions (kb_id)")
    conn.execute("CREATE INDEX idx_diagnose_reports_kb ON diagnose_reports (kb_id, created_at DESC)")


def _pg_migration_5_kb_retrieval_and_prompt(conn) -> None:
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN retrieval_mode TEXT")
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN rerank_k INTEGER")
    conn.execute("ALTER TABLE knowledge_bases ADD COLUMN system_prompt TEXT")


def _pg_migration_6_llm_models(conn) -> None:
    conn.execute(
        """
        CREATE TABLE llm_models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            protocol TEXT NOT NULL DEFAULT 'openai',
            base_url TEXT NOT NULL,
            api_key TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature DOUBLE PRECISION,
            max_tokens INTEGER,
            timeout DOUBLE PRECISION,
            is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


PG_MIGRATIONS = [
    _pg_migration_1_meta,
    _pg_migration_2_chat,
    _pg_migration_3_diagnose,
    _pg_migration_4_knowledge_bases,
    _pg_migration_5_kb_retrieval_and_prompt,
    _pg_migration_6_llm_models,
]


def _pg_internal_1_catalog(conn) -> None:
    conn.execute("""CREATE TABLE libraries (
        ws TEXT, kb TEXT, physical TEXT NOT NULL UNIQUE, original TEXT NOT NULL,
        config TEXT NOT NULL, generation TEXT, deleted INTEGER DEFAULT 0,
        PRIMARY KEY(ws, kb))""")
    conn.execute("""CREATE TABLE requests (
        ws TEXT, method TEXT, path TEXT, token TEXT, digest TEXT, result TEXT,
        PRIMARY KEY(ws, method, path, token))""")


def _pg_internal_2_jobs(conn) -> None:
    conn.execute("ALTER TABLE libraries ADD COLUMN cleaning TEXT")
    conn.execute("""CREATE TABLE jobs (
        seq BIGSERIAL NOT NULL,
        job_id TEXT PRIMARY KEY, physical TEXT REFERENCES libraries(physical),
        doc_id TEXT, revision TEXT, doc_name TEXT, filename TEXT, digest TEXT,
        params TEXT, status TEXT, created_at TEXT, finished_at TEXT,
        error_key TEXT DEFAULT '', error_reason TEXT DEFAULT '', trace TEXT,
        active INTEGER DEFAULT 0, chunk_count INTEGER DEFAULT 0, usage TEXT)""")
    conn.execute("CREATE INDEX by_document ON jobs(physical, doc_id, revision)")
    conn.execute("CREATE INDEX by_status ON jobs(status, physical)")
    conn.execute("CREATE UNIQUE INDEX one_active ON jobs(physical, doc_id) WHERE active=1")
    conn.execute("CREATE TABLE removed (physical TEXT, doc_id TEXT, PRIMARY KEY(physical, doc_id))")


PG_INTERNAL_MIGRATIONS = [_pg_internal_1_catalog, _pg_internal_2_jobs]

_PG_VERSION_TABLE = "_ragbase_schema_version"


def _ensure_pg_version_table(conn) -> None:
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_PG_VERSION_TABLE} ("
        "scope TEXT PRIMARY KEY, version INTEGER NOT NULL)"
    )


def current_version_postgres(conn, scope: str = "standalone") -> int:
    _ensure_pg_version_table(conn)
    row = conn.execute(f"SELECT version FROM {_PG_VERSION_TABLE} WHERE scope = ?", (scope,)).fetchone()
    return int(row[0]) if row else 0


def migrate_postgres(conn, migrations=PG_MIGRATIONS, *, scope: str = "standalone") -> int:
    """PostgreSQL 幂等迁移：使用事务级咨询锁串行化多进程启动，每步迁移与版本号在同一事务中提交。"""
    lock_key = 0x52414742 if scope == "standalone" else 0x52414749  # 'RAGB' / 'RAGI'
    _ensure_pg_version_table(conn)
    for index, step in enumerate(migrations):
        if current_version_postgres(conn, scope) > index:
            continue
        conn.execute("BEGIN")
        try:
            conn.execute("SELECT pg_advisory_xact_lock(?)", (lock_key,))
            if current_version_postgres(conn, scope) > index:
                conn.execute("ROLLBACK")
                continue
            step(conn)
            conn.execute(
                f"INSERT INTO {_PG_VERSION_TABLE} (scope, version) VALUES (?, ?) "
                "ON CONFLICT (scope) DO UPDATE SET version = excluded.version",
                (scope, index + 1),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return current_version_postgres(conn, scope)
