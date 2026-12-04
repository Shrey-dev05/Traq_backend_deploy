import asyncio
from collections import OrderedDict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def acquire_db_user_lock(db: AsyncSession, user_id: str) -> None:
    """
    Acquire a transaction-scoped advisory lock when backed by PostgreSQL so
    multi-worker / cross-restart schedule mutations stay serialized per user.
    """
    try:
        bind = db.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            await db.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:uid))"),
                {"uid": str(user_id)},
            )
    except Exception:
        pass


class UserLockRegistry:
    """
    Bounded registry of per-user asyncio locks.
    Ensures same-user mutating schedule operations serialize safely while
    allowing different users to run concurrently without head-of-line blocking.
    """

    def __init__(self, max_entries: int = 1024) -> None:
        self._max_entries = max(64, max_entries)
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()

    def get(self, user_id: str) -> asyncio.Lock:
        lock = self._locks.get(user_id)
        if lock is not None:
            self._locks.move_to_end(user_id)
            return lock

        if len(self._locks) >= self._max_entries:
            for key in list(self._locks.keys()):
                candidate = self._locks[key]
                if not candidate.locked():
                    self._locks.pop(key, None)
                    if len(self._locks) < self._max_entries:
                        break

        lock = asyncio.Lock()
        self._locks[user_id] = lock
        return lock


user_schedule_locks = UserLockRegistry()
