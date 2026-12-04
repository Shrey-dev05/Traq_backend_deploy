from datetime import datetime, date, timedelta, timezone
from typing import Optional, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete

from app.models.user import User
from app.models.task import Task, TaskSession
from app.models.schedule import Schedule, ScheduleBlock
from app.models.buffer import BufferSlot
from app.models.task_backlog import TaskBacklog
from app.schemas.lifecycle import (
    SessionCompletionState,
    ProgressDestination,
    TaskProgressUpdateRequest,
    TaskProgressResponse,
)

class TaskLifecycleService:
    """
    Manages task session progress, buffer management, and persistent Task Memory.
    Enforces non-negotiable rules:
    - Same Task ID is strictly preserved across sessions.
    - Capacity-limited daily buffers prevent calendar saturation.
    - Buffer overflow is durably preserved in Task Memory (never silently dropped).
    """

    async def record_task_progress(
        self,
        db: AsyncSession,
        user: User,
        task_id: str,
        request: TaskProgressUpdateRequest
    ) -> TaskProgressResponse:
        now = datetime.now(timezone.utc)
        current_iso_week = f"{now.isocalendar()[0]}-W{now.isocalendar()[1]:02d}"

        # 1. Fetch Task
        task_res = await db.execute(
            select(Task).where(Task.id == task_id, Task.user_id == user.id)
        )
        task = task_res.scalar_one_or_none()
        if not task:
            raise ValueError(f"Task {task_id} not found or not owned by user")

        # 2. Update Session if provided (scoped strictly to this task & user)
        if request.session_id:
            sess_res = await db.execute(
                select(TaskSession).where(
                    TaskSession.id == request.session_id,
                    TaskSession.task_id == task.id,
                    TaskSession.user_id == user.id,
                )
            )
            session = sess_res.scalar_one_or_none()
            if not session:
                raise ValueError(f"Session {request.session_id} not found for task {task_id}")
            if not session.actual_start_at:
                session.actual_start_at = session.planned_start_at or (
                    now - timedelta(minutes=request.actual_duration_minutes or 0)
                )
            session.actual_end_at = now
            session.status = request.completion_state.value.lower()
            session.session_notes = request.session_notes or request.blocker_reason

        if task.status in ("completed", "cancelled") and request.completion_state not in (
            SessionCompletionState.COMPLETED,
            SessionCompletionState.CANCELLED,
        ):
            raise ValueError(f"Task {task_id} is already {task.status} and cannot transition to {request.completion_state.value}")

        # 3. Handle Completion States
        destination = ProgressDestination.RESOLVED
        allocated_buffer = 0
        carryover = 0
        message = ""

        if request.completion_state == SessionCompletionState.COMPLETED:
            task.remaining_effort = 0
            task.status = "completed"
            task.completed_at = task.completed_at or now
            destination = ProgressDestination.RESOLVED
            message = "Task successfully marked completed. Remaining effort set to 0."
            await db.execute(
                update(TaskBacklog)
                .where(TaskBacklog.user_id == user.id, TaskBacklog.task_id == task.id)
                .values(is_archived=True)
            )

        elif request.completion_state == SessionCompletionState.PARTIALLY_COMPLETED:
            # Task ID is preserved
            rem_dur = request.remaining_duration_minutes
            if rem_dur is None:
                # Fallback: deduct elapsed duration if known, else halve
                base_rem = task.remaining_effort or task.estimated_duration or 30
                if request.actual_duration_minutes and request.actual_duration_minutes > 0:
                    rem_dur = max(5, base_rem - request.actual_duration_minutes)
                else:
                    rem_dur = max(15, base_rem // 2)

            if rem_dur <= 0:
                task.remaining_effort = 0
                task.status = "completed"
                task.completed_at = task.completed_at or now
                destination = ProgressDestination.RESOLVED
                message = "Remaining effort reached 0m — task marked completed."
                await db.execute(
                    update(TaskBacklog)
                    .where(TaskBacklog.user_id == user.id, TaskBacklog.task_id == task.id)
                    .values(is_archived=True)
                )
            else:
                task.remaining_effort = rem_dur
                task.status = "partially_completed"
                task.postponement_count += 1

                # Safely resize only confirmed/proposed ScheduleBlock(s) without overlapping next block
                active_sched_res = await db.execute(
                    select(Schedule.id).where(
                        Schedule.user_id == user.id,
                        Schedule.status.in_(["confirmed", "proposed"]),
                    )
                )
                active_sched_ids = [row[0] for row in active_sched_res.all()]
                if active_sched_ids:
                    for sched_id in active_sched_ids:
                        all_blk_res = await db.execute(
                            select(ScheduleBlock)
                            .where(ScheduleBlock.schedule_id == sched_id)
                            .order_by(ScheduleBlock.start_at)
                        )
                        all_blks = list(all_blk_res.scalars().all())
                        task_blks = [
                            b for b in all_blks
                            if b.block_type == "TASK_SESSION" and b.reference_id == task.id
                        ]
                        if len(task_blks) == 1:
                            blk = task_blks[0]
                            next_blk = next(
                                (b for b in all_blks if b.id != blk.id and b.start_at >= blk.start_at),
                                None,
                            )
                            desired_end = blk.start_at + timedelta(minutes=rem_dur)
                            if next_blk is not None:
                                max_safe_end = next_blk.start_at - timedelta(minutes=15)
                                if desired_end <= max_safe_end or desired_end <= blk.end_at:
                                    blk.end_at = desired_end
                            else:
                                blk.end_at = desired_end

                # Buffer Capacity Management
                app_weekday = (now.weekday() + 1) % 7 # 0=Sun, 1=Mon...
                buf_res = await db.execute(
                    select(BufferSlot)
                    .where(
                        BufferSlot.user_id == user.id,
                        BufferSlot.day_of_week == app_weekday
                    )
                    .order_by(BufferSlot.id)
                    .limit(1)
                )
                buffer_slot = buf_res.scalars().first()
                if not buffer_slot:
                    # Create default 60 min daily buffer slot
                    buffer_slot = BufferSlot(
                        user_id=user.id,
                        day_of_week=app_weekday,
                        start_time="17:00",
                        duration_minutes=60,
                        allocated_minutes=0
                    )
                    db.add(buffer_slot)
                    await db.flush()

                available_buffer = buffer_slot.duration_minutes - buffer_slot.allocated_minutes
                if available_buffer >= rem_dur:
                    # Fits within today's daily buffer
                    buffer_slot.allocated_minutes += rem_dur
                    allocated_buffer = rem_dur
                    destination = ProgressDestination.DAILY_BUFFER
                    message = f"Saved {rem_dur}m remaining. Schedule updated."
                else:
                    # Buffer full: Send overflow to Persistent Task Memory
                    backlog_entry = await self._ensure_task_in_backlog(
                        db=db,
                        user=user,
                        task=task,
                        origin_week=current_iso_week,
                        reason=request.session_notes or "Buffer capacity exhausted"
                    )
                    destination = ProgressDestination.TASK_MEMORY_BACKLOG
                    carryover = backlog_entry.carryover_count
                    message = f"Saved {rem_dur}m remaining. Buffer capacity exceeded ({available_buffer}m available vs {rem_dur}m needed); overflow preserved in Task Memory."

        elif request.completion_state == SessionCompletionState.MISSED:
            task.postponement_count += 1
            task.status = "inbox"
            backlog_entry = await self._ensure_task_in_backlog(
                db=db,
                user=user,
                task=task,
                origin_week=current_iso_week,
                reason="Task session missed or not started"
            )
            destination = ProgressDestination.TASK_MEMORY_BACKLOG
            carryover = backlog_entry.carryover_count
            message = "Task returned to Task Memory backlog for re-planning."

        elif request.completion_state == SessionCompletionState.BLOCKED:
            task.status = "blocked"
            task.postponement_count += 1
            destination = ProgressDestination.BLOCKED_QUEUE
            reason = request.blocker_reason or "Waiting on external dependency"
            await self._ensure_task_in_backlog(
                db=db,
                user=user,
                task=task,
                origin_week=current_iso_week,
                reason=reason,
                eligible_for_sunday=False # Paused until explicitly unblocked
            )
            message = f"Task marked blocked: '{reason}'. Excluded from automatic rescheduling."

        elif request.completion_state == SessionCompletionState.CANCELLED:
            task.status = "cancelled"
            task.remaining_effort = 0
            destination = ProgressDestination.CANCELLED
            message = "Task cancelled by user with audit trail."
            await db.execute(
                update(TaskBacklog)
                .where(TaskBacklog.user_id == user.id, TaskBacklog.task_id == task.id)
                .values(is_archived=True)
            )

        # Remove completed/cancelled/blocked/missed task blocks from active schedules so Today stays accurate
        should_remove_blocks = request.completion_state in (
            SessionCompletionState.COMPLETED,
            SessionCompletionState.CANCELLED,
            SessionCompletionState.BLOCKED,
            SessionCompletionState.MISSED,
        ) or (
            request.completion_state == SessionCompletionState.PARTIALLY_COMPLETED
            and task.remaining_effort <= 0
        )
        if should_remove_blocks:
            active_sched_res = await db.execute(
                select(Schedule.id).where(
                    Schedule.user_id == user.id,
                    Schedule.status.in_(["confirmed", "proposed"]),
                )
            )
            active_sched_ids = [row[0] for row in active_sched_res.all()]
            if active_sched_ids:
                await db.execute(
                    delete(ScheduleBlock).where(
                        ScheduleBlock.schedule_id.in_(active_sched_ids),
                        ScheduleBlock.block_type == "TASK_SESSION",
                        ScheduleBlock.reference_id == task.id,
                    )
                )

        await db.commit()
        await db.refresh(task)

        return TaskProgressResponse(
            task_id=task.id,
            title=task.title,
            status=task.status,
            remaining_effort=task.remaining_effort,
            completion_state=request.completion_state,
            destination=destination,
            message=message,
            allocated_buffer_minutes=allocated_buffer,
            carryover_count=carryover
        )

    async def _ensure_task_in_backlog(
        self,
        db: AsyncSession,
        user: User,
        task: Task,
        origin_week: str,
        reason: Optional[str] = None,
        eligible_for_sunday: bool = True
    ) -> TaskBacklog:
        res = await db.execute(
            select(TaskBacklog)
            .where(
                TaskBacklog.task_id == task.id,
                TaskBacklog.user_id == user.id,
                TaskBacklog.is_archived.is_(False)
            )
            .order_by(TaskBacklog.id)
            .limit(1)
        )
        backlog_item = res.scalars().first()
        if backlog_item:
            backlog_item.carryover_count += 1
            backlog_item.last_postponed_reason = reason
            backlog_item.eligible_for_sunday = eligible_for_sunday
        else:
            backlog_item = TaskBacklog(
                task_id=task.id,
                user_id=user.id,
                origin_week=origin_week,
                carryover_count=1,
                last_postponed_reason=reason,
                eligible_for_sunday=eligible_for_sunday,
                is_archived=False
            )
            db.add(backlog_item)

        await db.flush()
        return backlog_item

lifecycle_service = TaskLifecycleService()
