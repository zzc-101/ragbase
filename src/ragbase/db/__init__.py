"""关系数据库层（支持本地 SQLite 与远程 PostgreSQL）：连接 / 事务（core）与表结构迁移（migrations）。入口是 open_database()。"""
from ragbase.db.core import Database, DatabaseError, DatabaseIntegrityError, open_database
from ragbase.db.migrations import INTERNAL_MIGRATIONS, MIGRATIONS, PG_INTERNAL_MIGRATIONS, PG_MIGRATIONS, migrate
from ragbase.db.postgres import is_postgres_url, mask_dsn

__all__ = [
    "Database",
    "DatabaseError",
    "DatabaseIntegrityError",
    "INTERNAL_MIGRATIONS",
    "MIGRATIONS",
    "PG_INTERNAL_MIGRATIONS",
    "PG_MIGRATIONS",
    "is_postgres_url",
    "mask_dsn",
    "migrate",
    "open_database",
]
