from datetime import datetime, date, time, timedelta, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete

from app.models.user import User, UserPreference
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.schemas.simulation import (
    DailyBurnoutMetric,
    BurnoutCheckResponse,
    BurnoutRebalanceRequest,
    BurnoutRebalanceResponse,
)

class BurnoutGuardService:
    """
    Burnout Guard & Sustainable Cognitive Load Balancing Engine.
    Detects cognitive overload, sustained deep work without restorative breaks,
    and provides deterministic load rebalancing.
    """

    async def evaluate_burnout_risk(
        self,
        db: AsyncSession,
        user: User,
        start_date: Optional[date] = None,
        days_count: int = 7
    ) -> BurnoutCheckResponse:
        t_start = start_date or date.today()
        t_end = t_start + timedelta(days=days_count)

        # 1. User Preferences
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        max_focus = prefs.max_daily_focus_minutes if prefs else 360 # 6 hours

        # 2. Confirmed Schedule Blocks
        sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc())
            .limit(1)
        )
        cur_sched = sched_res.scalars().first()

        blocks: List[ScheduleBlock] = []
        if cur_sched:
            b_res = await db.execute(
                select(ScheduleBlock)
                .where(ScheduleBlock.schedule_id == cur_sched.id)
                .order_by(ScheduleBlock.start_at)
            )
            blocks = list(b_res.scalars().all())

        # Group blocks by date
        day_blocks_map: Dict[date, List[ScheduleBlock]] = {}
        for b in blocks:
            b_date = (b.start_at.date() if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc).date())
            day_blocks_map.setdefault(b_date, []).append(b)

        daily_metrics: List[DailyBurnoutMetric] = []
        overloaded_days = 0
        overall_severity = 0 # 0=LOW, 1=MODERATE, 2=HIGH, 3=CRITICAL
        recommendations: List[str] = []

        for i in range(days_count):
            curr_date = t_start + timedelta(days=i)
            day_items = day_blocks_map.get(curr_date, [])

            total_focus = 0
            deep_work = 0
            break_mins = 0

            # Calculate focus minutes and breaks
            prev_end: Optional[datetime] = None
            for item in day_items:
                if item.block_type == "TASK_SESSION":
                    dur = int((item.end_at - item.start_at).total_seconds() // 60)
                    total_focus += dur
                    if dur >= 60:
                        deep_work += dur

                    if prev_end:
                        gap = int((item.start_at - prev_end).total_seconds() // 60)
                        if gap >= 10:
                            break_mins += gap
                    prev_end = item.end_at
                elif item.block_type == "BUFFER":
                    dur = int((item.end_at - item.start_at).total_seconds() // 60)
                    break_mins += dur

            # Assess Risk
            warning: Optional[str] = None
            if total_focus >= max_focus + 60 or deep_work >= 360:
                risk = "CRITICAL"
                is_overloaded = True
                warning = f"Severe overload: {total_focus}m focus ({deep_work}m deep work) exceeds safety limit of {max_focus}m."
                severity = 3
            elif total_focus > max_focus:
                risk = "HIGH"
                is_overloaded = True
                warning = f"High load: {total_focus}m focus exceeds recommended daily maximum ({max_focus}m)."
                severity = 2
            elif total_focus >= max_focus - 60:
                risk = "MODERATE"
                is_overloaded = False
                severity = 1
            else:
                risk = "LOW"
                is_overloaded = False
                severity = 0

            if is_overloaded:
                overloaded_days += 1
                recommendations.append(f"On {curr_date.strftime('%A')}, defer lower-priority tasks to bring focus under {max_focus}m.")

            if break_mins < 30 and total_focus > 180:
                recommendations.append(f"On {curr_date.strftime('%A')}, add at least 30m of restorative breaks between sessions.")

            overall_severity = max(overall_severity, severity)

            daily_metrics.append(DailyBurnoutMetric(
                target_date=curr_date,
                total_focus_minutes=total_focus,
                deep_work_minutes=deep_work,
                break_minutes=break_mins,
                max_daily_focus_allowed=max_focus,
                risk_level=risk,
                is_overloaded=is_overloaded,
                warning=warning
            ))

        severity_map = {0: "LOW", 1: "MODERATE", 2: "HIGH", 3: "CRITICAL"}
        overall_risk = severity_map[overall_severity]

        if not recommendations:
            recommendations.append("Healthy pacing observed. Focus workload and breaks are well-balanced.")

        return BurnoutCheckResponse(
            overall_risk_level=overall_risk,
            days_evaluated=daily_metrics,
            overloaded_days_count=overloaded_days,
            recommendations=list(set(recommendations)),
            rebalance_available=overloaded_days > 0
        )

    async def rebalance_schedule(
        self,
        db: AsyncSession,
        user: User,
        target_date: Optional[date] = None,
        strategy: str = "DEFER_LOW_PRIORITY"
    ) -> BurnoutRebalanceResponse:
        t_date = target_date or date.today()

        # Load confirmed schedule
        sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc())
            .limit(1)
        )
        cur_sched = sched_res.scalars().first()
        if not cur_sched:
            raise ValueError("No confirmed schedule available to rebalance")

        # Load blocks for target date
        blocks_res = await db.execute(
            select(ScheduleBlock)
            .where(ScheduleBlock.schedule_id == cur_sched.id)
            .order_by(ScheduleBlock.start_at)
        )
        day_blocks = [
            b for b in blocks_res.scalars().all()
            if (b.start_at.date() if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc).date()) == t_date
        ]

        task_sessions = [b for b in day_blocks if b.block_type == "TASK_SESSION" and not b.is_locked]
        if not task_sessions:
            return BurnoutRebalanceResponse(
                strategy_applied=strategy,
                tasks_deferred_count=0,
                breaks_inserted_count=0,
                freed_focus_minutes=0,
                new_risk_level="LOW",
                message="No flexible task sessions found on this day to rebalance."
            )

        deferred_count = 0
        breaks_count = 0
        freed_minutes = 0

        if strategy in ["DEFER_LOW_PRIORITY", "CAP_AT_6_HOURS"]:
            # Pick the last scheduled flexible session to defer
            block_to_defer = task_sessions[-1]
            dur = int((block_to_defer.end_at - block_to_defer.start_at).total_seconds() // 60)
            freed_minutes += dur
            deferred_count += 1

            # Transfer to TaskBacklog without creating duplicate rows
            if block_to_defer.reference_id:
                existing_bl_res = await db.execute(
                    select(TaskBacklog)
                    .where(
                        TaskBacklog.user_id == user.id,
                        TaskBacklog.task_id == block_to_defer.reference_id,
                        TaskBacklog.is_archived.is_(False),
                    )
                    .limit(1)
                )
                existing_bl = existing_bl_res.scalars().first()
                if existing_bl:
                    existing_bl.carryover_count += 1
                    existing_bl.last_postponed_reason = "Burnout Guard automated workload rebalancing"
                    existing_bl.eligible_for_sunday = True
                else:
                    backlog_item = TaskBacklog(
                        user_id=user.id,
                        task_id=block_to_defer.reference_id,
                        origin_week=t_date.strftime("%Y-W%W"),
                        carryover_count=1,
                        last_postponed_reason="Burnout Guard automated workload rebalancing",
                        eligible_for_sunday=True
                    )
                    db.add(backlog_item)

            # Delete the block from active schedule
            await db.delete(block_to_defer)

        elif strategy == "INSERT_BUFFER_BREAK":
            # Insert 30-min buffer between sessions
            mid_idx = len(task_sessions) // 2
            target_block = task_sessions[mid_idx]
            buffer_start = target_block.end_at
            buffer_end = buffer_start + timedelta(minutes=30)
            buffer_block = ScheduleBlock(
                schedule_id=cur_sched.id,
                block_type="BUFFER",
                title="☕ Restorative Recovery Buffer",
                start_at=buffer_start,
                end_at=buffer_end,
                is_locked=True
            )
            db.add(buffer_block)
            breaks_count += 1

        await db.commit()

        return BurnoutRebalanceResponse(
            strategy_applied=strategy,
            tasks_deferred_count=deferred_count,
            breaks_inserted_count=breaks_count,
            freed_focus_minutes=freed_minutes,
            new_risk_level="MODERATE",
            message=f"Applied {strategy}: freed {freed_minutes}m of focus capacity."
        )

burnout_guard_service = BurnoutGuardService()
