from typing import Any, Dict
from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.task_memory import task_memory_manager
from app.models.user import User
from app.productivity.user_profile import user_personalization_service


class ContextRetrievalService:
    """
    Retrieves privacy-safe, user-scoped productivity & backlog context for AI
    planning and feedback interpretation without exposing secrets or cross-user records.
    """

    async def get_planning_context(self, db: AsyncSession, user: User) -> Dict[str, Any]:
        backlog = await task_memory_manager.list_unresolved_backlog(db, user)
        personalization = await user_personalization_service.get_personalization_snapshot(
            db, user
        )
        return {
            "timezone": user.timezone or "UTC",
            "unresolved_backlog_count": len(backlog),
            "top_carryover_tasks": backlog[:5],
            "chronotype": personalization["chronotype"],
            "energy_peak_window": personalization["energy_peak_window"],
            "overall_bias_multiplier": personalization["overall_bias_multiplier"],
            "workload_realism": personalization["workload_realism"],
        }


context_retrieval_service = ContextRetrievalService()
