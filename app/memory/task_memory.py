from typing import List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.models.user import User


class TaskMemoryManager:
    """
    Stage 7 Durable Task Memory Accessor.
    Retrieves carryover backlog items, repeated postponements, and blocked work
    strictly scoped to the authenticated user.
    """

    async def list_unresolved_backlog(
        self,
        db: AsyncSession,
        user: User,
        only_sunday_eligible: bool = False,
    ) -> List[dict]:
        stmt = (
            select(TaskBacklog, Task)
            .join(Task, TaskBacklog.task_id == Task.id)
            .where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.is_archived.is_(False),
                Task.status.in_(["inbox", "scheduled", "partially_completed", "blocked"]),
            )
        )
        if only_sunday_eligible:
            stmt = stmt.where(TaskBacklog.eligible_for_sunday.is_(True))
        stmt = stmt.order_by(TaskBacklog.carryover_count.desc())

        rows = (await db.execute(stmt)).all()
        return [
            {
                "backlog_id": bl.id,
                "task_id": t.id,
                "title": t.title,
                "category": t.category,
                "priority": t.priority,
                "remaining_effort": t.remaining_effort,
                "carryover_count": bl.carryover_count,
                "postponement_count": t.postponement_count,
                "last_postponed_reason": bl.last_postponed_reason,
                "eligible_for_sunday": bl.eligible_for_sunday,
            }
            for bl, t in rows
        ]


task_memory_manager = TaskMemoryManager()
