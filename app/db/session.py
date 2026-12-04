import os
from typing import AsyncGenerator
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from app.core.config import normalize_database_url_and_connect_args, settings
from app.db.base import Base

normalized_database_url, connect_args = normalize_database_url_and_connect_args(settings.DATABASE_URL)
is_sqlite = normalized_database_url.startswith("sqlite")
engine_kwargs = {}
if not is_sqlite:
    engine_kwargs = {
        "pool_pre_ping": True,
        "pool_size": 4,
        "max_overflow": 4,
        "pool_timeout": 15,
        "pool_recycle": 1800,
    }

sql_echo = os.getenv("SQLALCHEMY_ECHO", "false").lower() == "true"

engine = create_async_engine(
    normalized_database_url,
    echo=sql_echo,
    future=True,
    connect_args=connect_args,
    **engine_kwargs,
)

if is_sqlite:
    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("PRAGMA cache_size=-16000")
        finally:
            cursor.close()

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

async def init_db():
    if not settings.should_auto_create_tables:
        return
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if is_sqlite:
            def _ensure_columns(sync_conn):
                prod_cols = {
                    row[1]
                    for row in sync_conn.exec_driver_sql("PRAGMA table_info(productivity_profiles)").fetchall()
                }
                if prod_cols and "focus_windows_json" not in prod_cols:
                    sync_conn.exec_driver_sql(
                        "ALTER TABLE productivity_profiles ADD COLUMN focus_windows_json TEXT DEFAULT '[]'"
                    )

                task_cols = {
                    row[1]
                    for row in sync_conn.exec_driver_sql("PRAGMA table_info(tasks)").fetchall()
                }
                if task_cols and "subtasks_json" not in task_cols:
                    sync_conn.exec_driver_sql(
                        "ALTER TABLE tasks ADD COLUMN subtasks_json TEXT NOT NULL DEFAULT '[]'"
                    )
                if task_cols and "idempotency_key" not in task_cols:
                    sync_conn.exec_driver_sql(
                        "ALTER TABLE tasks ADD COLUMN idempotency_key VARCHAR(64)"
                    )

                pref_cols = {
                    row[1]
                    for row in sync_conn.exec_driver_sql("PRAGMA table_info(user_preferences)").fetchall()
                }
                if pref_cols and "groq_api_key_encrypted" not in pref_cols:
                    sync_conn.exec_driver_sql(
                        "ALTER TABLE user_preferences ADD COLUMN groq_api_key_encrypted TEXT"
                    )

                for index_sql in (
                    "CREATE INDEX IF NOT EXISTS ix_tasks_user_status_created ON tasks (user_id, status, created_at)",
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_tasks_user_idempotency ON tasks (user_id, idempotency_key)",
                    "CREATE INDEX IF NOT EXISTS ix_task_sessions_user_task ON task_sessions (user_id, task_id)",
                    "CREATE INDEX IF NOT EXISTS ix_schedules_user_status_created ON schedules (user_id, status, created_at)",
                    "CREATE INDEX IF NOT EXISTS ix_schedule_blocks_sched_start ON schedule_blocks (schedule_id, start_at)",
                    "CREATE INDEX IF NOT EXISTS ix_routine_items_user_day ON routine_items (user_id, day_of_week)",
                    "CREATE INDEX IF NOT EXISTS ix_commitments_user_start ON commitments (user_id, start_at)",
                    "CREATE INDEX IF NOT EXISTS ix_task_backlog_user_arch_carry ON task_backlog (user_id, is_archived, carryover_count)",
                    "CREATE INDEX IF NOT EXISTS ix_milestones_user_horizon_comp ON milestones (user_id, horizon, is_completed)",
                ):
                    sync_conn.exec_driver_sql(index_sql)

            await conn.run_sync(_ensure_columns)


async def dispose_db() -> None:
    await engine.dispose()
