from datetime import date, datetime, timedelta, timezone
from typing import List, Tuple, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.models.user import User, UserPreference
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.schemas.lifecycle import (
    TaskMemoryBacklogItem,
    SundayRecoveryPlanResponse,
)
from app.services.availability_service import availability_engine

class SundayRecoveryService:
    """
    Saturday Review & Sunday Recovery Engine.
    Executes the Weekly Catch-Up Algorithm:
    - Collects unfinished/partial tasks carried over from Mon-Sat
    - Calculates genuine net Sunday capacity after sleep, routines, and rest
    - Ranks backlog items by priority, deadline, and carryover count
    - Schedules only what fits without force-fitting
    - Preserves overflow in Task Memory for Monday's weekly planning cycle
    """

    PRIORITY_SCORES = {"P1": 1000, "P2": 500, "P3": 200, "P4": 50}

    async def generate_sunday_recovery_plan(
        self,
        db: AsyncSession,
        user: User,
        reference_date: Optional[date] = None
    ) -> SundayRecoveryPlanResponse:
        try:
            tz = ZoneInfo((user.timezone or "").strip() or "UTC")
            local_today = datetime.now(timezone.utc).astimezone(tz).date()
        except (ZoneInfoNotFoundError, Exception):
            local_today = date.today()
        ref_d = reference_date or local_today
        # Find next Sunday: Python weekday Mon=0 ... Sun=6
        days_ahead = (6 - ref_d.weekday()) % 7
        if days_ahead == 0 and ref_d.weekday() == 6:
            sunday_date = ref_d
        else:
            sunday_date = ref_d + timedelta(days=days_ahead)

        # Check user Sunday recovery preference
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        if prefs and not prefs.sunday_recovery_enabled:
            usable_capacity = 0
        else:
            # 1. Calculate remaining Sunday capacity (accounting for already-scheduled Sunday tasks)
            day_cap = await availability_engine.calculate_day_capacity(
                db=db, user=user, target_date=sunday_date
            )
            usable_capacity = day_cap.remaining_usable_minutes

        # 2. Query Eligible Backlog Tasks
        query = (
            select(TaskBacklog, Task)
            .join(Task, TaskBacklog.task_id == Task.id)
            .where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.eligible_for_sunday.is_(True),
                TaskBacklog.is_archived.is_(False),
                Task.status.in_(["inbox", "scheduled", "partially_completed"])
            )
        )
        res = await db.execute(query)
        rows = res.all()

        candidate_items: List[Tuple[TaskBacklog, Task]] = []
        for bl, t in rows:
            candidate_items.append((bl, t))

        # 3. Rank Backlog Items
        def backlog_rank(row: Tuple[TaskBacklog, Task]):
            bl, t = row
            p_score = self.PRIORITY_SCORES.get(t.priority, 100)
            carryover_bonus = bl.carryover_count * 100
            has_deadline = 1 if t.deadline else 0
            # Higher score first -> negative key
            return (-(p_score + carryover_bonus + (500 if has_deadline else 0)), t.remaining_effort)

        sorted_candidates = sorted(candidate_items, key=backlog_rank)

        # 4. Schedule What Fits into Sunday Net Capacity
        scheduled: List[TaskMemoryBacklogItem] = []
        overflow: List[TaskMemoryBacklogItem] = []
        running_capacity = usable_capacity

        for bl, t in sorted_candidates:
            item_schema = TaskMemoryBacklogItem(
                id=bl.id,
                task_id=t.id,
                title=t.title,
                category=t.category,
                priority=t.priority,
                remaining_effort=t.remaining_effort,
                origin_week=bl.origin_week,
                carryover_count=bl.carryover_count,
                postponement_count=t.postponement_count,
                last_postponed_reason=bl.last_postponed_reason,
                eligible_for_sunday=bl.eligible_for_sunday,
                deadline=t.deadline
            )

            if t.remaining_effort <= running_capacity:
                scheduled.append(item_schema)
                running_capacity -= t.remaining_effort
            else:
                overflow.append(item_schema)

        msg = (
            f"Scheduled {len(scheduled)} backlog items ({usable_capacity - running_capacity}m) into Sunday capacity. "
            f"{len(overflow)} items preserved in Task Memory for next week."
        )

        return SundayRecoveryPlanResponse(
            sunday_date=sunday_date,
            net_usable_capacity_minutes=usable_capacity,
            scheduled_backlog_items=scheduled,
            overflow_backlog_items=overflow,
            policy_enforced="SUNDAY_BACKLOG_RECOVERY_ONLY",
            message=msg
        )

sunday_recovery_service = SundayRecoveryService()
