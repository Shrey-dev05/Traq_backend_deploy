import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, update

from app.models.user import User
from app.models.task import Task
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task_backlog import TaskBacklog
from app.schemas.productivity import (
    PostponementDiagnostic,
    PostponementRemedyResponse,
)
from app.services.calibration_service import calibration_service

class PostponementService:
    """
    Postponement & Deferral Diagnosis Engine.
    Identifies chronic rollover tasks, identifies psychological/capacity friction factors,
    and generates automated decomposition and rescheduling remedies.
    """

    async def diagnose_postponed_tasks(
        self,
        db: AsyncSession,
        user: User
    ) -> List[PostponementDiagnostic]:
        profile = await calibration_service.get_or_create_profile(db, user)

        # 1. Gather all active (non-archived, uncompleted) tasks in backlog
        backlog_res = await db.execute(
            select(TaskBacklog, Task)
            .join(Task, TaskBacklog.task_id == Task.id)
            .where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.is_archived.is_(False),
                Task.status.notin_(["completed", "cancelled"]),
            )
        )
        backlog_items = backlog_res.all()

        diagnostics: List[PostponementDiagnostic] = []
        seen_task_ids = set()

        for backlog, task in backlog_items:
            seen_task_ids.add(task.id)
            carryover = backlog.carryover_count
            eff = task.remaining_effort or task.estimated_duration

            # Friction factor analysis
            if eff >= 90:
                factor = "OVERSIZED_TASK"
                details = f"Task requires {eff}m of effort. Large undivided blocks trigger task aversion; breaking into 30m sessions reduces friction."
            elif carryover >= 3:
                factor = "CHRONIC_AVOIDANCE"
                details = f"Carried over {carryover} times. Consider renegotiating priority, delegating, or dropping non-essential scope."
            elif task.cognitive_load == "deep_work" and profile.deep_work_bias_ratio > 1.2:
                factor = "ENERGY_MISMATCH"
                details = "Deep work task repeatedly missed in afternoon windows. Scheduling strictly in morning peak hours is recommended."
            else:
                factor = "VAGUE_DEFINITION"
                details = "Task lacks small concrete next physical actions. Formulating immediate first steps resolves inertia."

            diagnostics.append(PostponementDiagnostic(
                task_id=task.id,
                title=task.title,
                carryover_count=carryover,
                original_estimated_duration=eff,
                cognitive_load=task.cognitive_load,
                primary_friction_factor=factor,
                diagnosis_details=details,
                available_remedies=["DECOMPOSE_30M", "SHIFT_MORNING_PEAK", "DOWNGRADE_PRIORITY"]
            ))

        # 2. Also check active tasks with status in ['blocked', 'partially_completed'] or oversized tasks (>= 90 mins)
        active_candidates_res = await db.execute(
            select(Task)
            .where(
                Task.user_id == user.id,
                Task.status.in_(["inbox", "scheduled", "in_progress", "blocked", "partially_completed"])
            )
        )
        for t in active_candidates_res.scalars().all():
            if t.id in seen_task_ids:
                continue

            eff = t.remaining_effort or t.estimated_duration
            if t.status == "blocked":
                seen_task_ids.add(t.id)
                diagnostics.append(PostponementDiagnostic(
                    task_id=t.id,
                    title=t.title,
                    carryover_count=1,
                    original_estimated_duration=eff,
                    cognitive_load=t.cognitive_load,
                    primary_friction_factor="EXTERNAL_DEPENDENCY_BLOCK",
                    diagnosis_details="Task is explicitly marked as blocked by external dependencies or approvals.",
                    available_remedies=["DOWNGRADE_PRIORITY"]
                ))
            elif eff >= 90:
                seen_task_ids.add(t.id)
                diagnostics.append(PostponementDiagnostic(
                    task_id=t.id,
                    title=t.title,
                    carryover_count=0,
                    original_estimated_duration=eff,
                    cognitive_load=t.cognitive_load,
                    primary_friction_factor="OVERSIZED_TASK",
                    diagnosis_details=f"Task requires {eff}m of continuous focus. Oversized blocks trigger cognitive avoidance; breaking into 30m sessions reduces friction.",
                    available_remedies=["DECOMPOSE_30M", "SHIFT_MORNING_PEAK", "DOWNGRADE_PRIORITY"]
                ))

        return diagnostics

    async def apply_remedy(
        self,
        db: AsyncSession,
        user: User,
        task_id: str,
        remedy_type: str
    ) -> PostponementRemedyResponse:
        res = await db.execute(
            select(Task).where(Task.id == task_id, Task.user_id == user.id)
        )
        task = res.scalar_one_or_none()
        if not task:
            raise ValueError("Task not found or not owned by user")

        if remedy_type == "DECOMPOSE_30M":
            dur = task.remaining_effort or task.estimated_duration
            num_parts = max(2, (dur + 29) // 30)
            base_part = dur // num_parts
            remainder = dur % num_parts
            subtask_ids = []

            for i in range(1, num_parts + 1):
                chunk_dur = max(15, base_part + (1 if i <= remainder else 0))
                subtask = Task(
                    user_id=user.id,
                    title=f"{task.title} (Part {i}/{num_parts})",
                    description=f"Decomposed subtask {i} of {num_parts} from parent task '{task.title}'",
                    category=task.category,
                    estimated_duration=chunk_dur,
                    remaining_effort=chunk_dur,
                    min_session_duration=max(15, min(30, chunk_dur)),
                    cognitive_load=task.cognitive_load,
                    priority=task.priority,
                    preferred_window=task.preferred_window,
                    deadline=task.deadline,
                    status="inbox"
                )
                db.add(subtask)
                await db.flush()
                subtask_ids.append(subtask.id)

            # Mark completed cleanly (NOT invalid 'archived') and clear active blocks/backlog
            task.status = "completed"
            task.remaining_effort = 0
            task.completed_at = task.completed_at or datetime.now(timezone.utc)

            sched_ids_res = await db.execute(select(Schedule.id).where(Schedule.user_id == user.id))
            sched_ids = [row[0] for row in sched_ids_res.all()]
            if sched_ids:
                await db.execute(
                    delete(ScheduleBlock).where(
                        ScheduleBlock.schedule_id.in_(sched_ids),
                        ScheduleBlock.reference_id == task.id,
                    )
                )
            await db.execute(
                update(TaskBacklog)
                .where(TaskBacklog.user_id == user.id, TaskBacklog.task_id == task.id)
                .values(is_archived=True)
            )
            await db.commit()

            return PostponementRemedyResponse(
                task_id=task.id,
                remedy_applied="DECOMPOSE_30M",
                status="applied",
                message=f"Successfully decomposed '{task.title}' into {num_parts} focus sessions totaling {dur}m.",
                subtask_ids=subtask_ids
            )

        elif remedy_type == "SHIFT_MORNING_PEAK":
            task.cognitive_load = "deep_work"
            task.priority = "P1"
            task.preferred_window = "morning"
            await db.commit()
            return PostponementRemedyResponse(
                task_id=task.id,
                remedy_applied="SHIFT_MORNING_PEAK",
                status="applied",
                message=f"Shifted '{task.title}' to P1 Deep Work; will be scheduled into peak morning hours on next optimization run."
            )

        elif remedy_type == "DOWNGRADE_PRIORITY":
            task.priority = "P4"
            task.deadline = None
            await db.commit()
            return PostponementRemedyResponse(
                task_id=task.id,
                remedy_applied="DOWNGRADE_PRIORITY",
                status="applied",
                message=f"Downgraded '{task.title}' to P4 (Someday/Maybe) to alleviate calendar pressure."
            )

        else:
            raise ValueError(f"Unknown remedy type: {remedy_type}")

postponement_service = PostponementService()
