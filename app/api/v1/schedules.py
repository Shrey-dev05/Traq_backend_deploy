from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Literal, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import case, select, update
from sqlalchemy.orm import selectinload

from app.core.concurrency import acquire_db_user_lock, user_schedule_locks
from app.db.session import get_db
from app.models.user import User
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task, TaskSession
from app.api.deps import get_current_user
from app.schemas.schedule import (
    ScheduleBlockSchema,
    ScheduleGenerationRequest,
    ScheduleProposalResponse,
    ScheduleConfirmationResponse,
    UnscheduledTaskDetail,
)
from app.scheduling.conflict_resolver import conflict_resolution_service
from app.services.optimizer_service import scheduling_optimizer

router = APIRouter()


class ScheduleApproveRequest(BaseModel):
    schedule_id: str


class CommitBlockItem(BaseModel):
    task_id: str
    title: Optional[str] = None
    start_at: datetime
    end_at: datetime


class CommitOverrideSlot(BaseModel):
    start_at: Optional[datetime] = None
    end_at: Optional[datetime] = None
    keep_unscheduled: bool = False


class CommitBlocksRequest(BaseModel):
    blocks: List[CommitBlockItem] = Field(..., min_length=1)
    target_date: Optional[date] = None
    replace_existing_for_task: bool = True
    conflict_strategy: Literal["auto_reschedule", "smart_check"] = "auto_reschedule"
    current_time_hhmm: Optional[str] = None
    reschedule_overrides: Optional[Dict[str, CommitOverrideSlot]] = None


@router.post(
    "/generate",
    response_model=ScheduleProposalResponse,
    summary="Generate optimized schedule with OR-Tools CP-SAT and independent validation"
)
async def generate_schedule(
    request: ScheduleGenerationRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Executes the Scheduling Optimizer (Google OR-Tools CP-SAT):
    - Guarantees zero hard-constraint violations (H1-H7).
    - Multi-objective soft priorities (P1-P4, energy fit, load balancing).
    - Returns explainable proposals with unscheduled task diagnostics and evidence-based confidence score.
    """
    proposal = await scheduling_optimizer.generate_schedule(
        db=db,
        user=current_user,
        start_date=request.start_date,
        end_date=request.end_date,
        apply_minimum_disruption=request.apply_minimum_disruption,
        current_time_hhmm=request.current_time_hhmm,
        respect_current_time=request.respect_current_time,
        focus_start_hhmm=request.focus_start_hhmm,
        focus_end_hhmm=request.focus_end_hhmm,
        work_start_hhmm=request.work_start_hhmm,
        work_end_hhmm=request.work_end_hhmm,
        enforce_daily_focus_cap=request.enforce_daily_focus_cap,
    )
    return proposal


@router.post(
    "/optimize",
    response_model=ScheduleProposalResponse,
    summary="Run the OR-Tools CP-SAT schedule optimizer"
)
async def optimize_schedule(
    request: ScheduleGenerationRequest = ScheduleGenerationRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    return await scheduling_optimizer.generate_schedule(
        db=db,
        user=current_user,
        start_date=request.start_date,
        end_date=request.end_date,
        apply_minimum_disruption=request.apply_minimum_disruption,
        current_time_hhmm=request.current_time_hhmm,
        respect_current_time=request.respect_current_time,
        focus_start_hhmm=request.focus_start_hhmm,
        focus_end_hhmm=request.focus_end_hhmm,
        work_start_hhmm=request.work_start_hhmm,
        work_end_hhmm=request.work_end_hhmm,
        enforce_daily_focus_cap=request.enforce_daily_focus_cap,
    )


@router.post(
    "/approve",
    response_model=ScheduleConfirmationResponse,
    summary="Approve and activate a proposed schedule version"
)
async def approve_schedule(
    request: ScheduleApproveRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    return await confirm_schedule(id=request.schedule_id, current_user=current_user, db=db)

@router.post(
    "/{id}/confirm",
    response_model=ScheduleConfirmationResponse,
    summary="Confirm and activate proposed schedule version atomically"
)
async def confirm_schedule(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    async with user_schedule_locks.get(current_user.id):
        return await _confirm_schedule_locked(id=id, current_user=current_user, db=db)


async def _confirm_schedule_locked(
    id: str,
    current_user: User,
    db: AsyncSession,
):
    await acquire_db_user_lock(db, current_user.id)
    # 1. Load Proposed Schedule
    result = await db.execute(
        select(Schedule).where(Schedule.id == id, Schedule.user_id == current_user.id)
    )
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Schedule proposal not found"
        )

    if schedule.status in ("rejected", "superseded"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot confirm a schedule with status '{schedule.status}'."
        )
    if schedule.status == "confirmed":
        return ScheduleConfirmationResponse(
            schedule_id=schedule.id,
            version_number=schedule.version_number,
            status="confirmed",
            message="Schedule is already confirmed."
        )

    # 2. Mark previous confirmed schedules as superseded
    await db.execute(
        update(Schedule)
        .where(Schedule.user_id == current_user.id, Schedule.status == "confirmed")
        .values(status="superseded")
    )

    # 3. Activate current schedule
    schedule.status = "confirmed"
    schedule.version_number += 1

    # Sync scheduled status on tasks referenced by confirmed blocks
    blk_res = await db.execute(
        select(ScheduleBlock.reference_id).where(
            ScheduleBlock.schedule_id == schedule.id,
            ScheduleBlock.block_type == "TASK_SESSION",
            ScheduleBlock.reference_id.isnot(None),
        )
    )
    sched_task_ids = [row[0] for row in blk_res.all() if row[0]]
    if sched_task_ids:
        await db.execute(
            update(Task)
            .where(
                Task.user_id == current_user.id,
                Task.id.in_(sched_task_ids),
                Task.status == "inbox",
            )
            .values(status="scheduled")
        )
        await db.execute(
            update(Task)
            .where(
                Task.user_id == current_user.id,
                Task.status == "scheduled",
                Task.id.notin_(sched_task_ids),
            )
            .values(status="inbox")
        )
    else:
        await db.execute(
            update(Task)
            .where(Task.user_id == current_user.id, Task.status == "scheduled")
            .values(status="inbox")
        )

    await db.commit()
    await db.refresh(schedule)

    return ScheduleConfirmationResponse(
        schedule_id=schedule.id,
        version_number=schedule.version_number,
        status="confirmed",
        message="Schedule proposal successfully confirmed and activated."
    )


@router.get(
    "/current",
    response_model=Optional[ScheduleProposalResponse],
    summary="Fetch the authenticated user's active confirmed schedule or latest proposal"
)
async def get_current_schedule(
    include_proposed: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    allowed_statuses = ["confirmed", "proposed"] if include_proposed else ["confirmed"]
    priority_order = case(
        (Schedule.status == "confirmed", 0),
        (Schedule.status == "proposed", 1),
        else_=2,
    )
    result = await db.execute(
        select(Schedule)
        .options(selectinload(Schedule.blocks))
        .where(
            Schedule.user_id == current_user.id,
            Schedule.status.in_(allowed_statuses),
        )
        .order_by(priority_order, Schedule.created_at.desc())
        .limit(1)
    )
    schedule = result.scalar_one_or_none()
    if not schedule:
        return None

    active_tasks_res = await db.execute(
        select(Task.id).where(
            Task.user_id == current_user.id,
            Task.status.in_(["inbox", "scheduled", "in_progress", "partially_completed"]),
        )
    )
    active_task_ids = {row[0] for row in active_tasks_res.all()}

    sorted_blocks = [
        b
        for b in sorted(schedule.blocks, key=lambda b: b.start_at)
        if b.block_type != "TASK_SESSION" or not b.reference_id or b.reference_id in active_task_ids
    ]
    def _utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    block_schemas = [
        ScheduleBlockSchema(
            id=b.id,
            block_type=b.block_type,
            reference_id=b.reference_id,
            title=b.title,
            start_at=_utc(b.start_at),
            end_at=_utc(b.end_at),
            duration_minutes=max(1, int((_utc(b.end_at) - _utc(b.start_at)).total_seconds() // 60)),
            is_locked=b.is_locked,
            metadata={},
        )
        for b in sorted_blocks
    ]

    exp = schedule.explanation or {}
    unscheduled_raw = exp.get("unscheduled_tasks") or []
    unscheduled = []
    for item in unscheduled_raw:
        try:
            unscheduled.append(UnscheduledTaskDetail(**item))
        except Exception:
            pass

    diagnostics = exp.get("objective_diagnostics") or {}
    scheduled_task_count = sum(1 for b in block_schemas if b.block_type == "TASK_SESSION")

    return ScheduleProposalResponse(
        schedule_id=schedule.id,
        version_number=schedule.version_number,
        status=schedule.status,
        start_date=schedule.start_date,
        end_date=schedule.end_date,
        confidence_score=schedule.confidence_score,
        scheduled_task_count=scheduled_task_count,
        unscheduled_task_count=len(unscheduled),
        blocks=block_schemas,
        unscheduled_tasks=unscheduled,
        objective_diagnostics=diagnostics,
        validation_status="VALID",
    )


@router.post(
    "/{id}/reject",
    response_model=ScheduleConfirmationResponse,
    summary="Reject a proposed schedule version without modifying confirmed schedule"
)
async def reject_schedule(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Schedule).where(Schedule.id == id, Schedule.user_id == current_user.id)
    )
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Schedule proposal not found"
        )
    if schedule.status == "confirmed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot reject an already confirmed schedule"
        )

    schedule.status = "rejected"
    await db.commit()
    await db.refresh(schedule)

    return ScheduleConfirmationResponse(
        schedule_id=schedule.id,
        version_number=schedule.version_number,
        status="rejected",
        message="Schedule proposal rejected; confirmed schedule remains intact."
    )


@router.post(
    "/commit-blocks",
    response_model=ScheduleProposalResponse,
    summary="Schedule one or more tasks directly into the user's confirmed schedule",
)
async def commit_blocks(
    request: CommitBlocksRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    async with user_schedule_locks.get(current_user.id):
        return await _commit_blocks_locked(request=request, current_user=current_user, db=db)


async def _commit_blocks_locked(
    request: CommitBlocksRequest,
    current_user: User,
    db: AsyncSession,
):
    from datetime import timezone
    import json

    await acquire_db_user_lock(db, current_user.id)

    def _to_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    requested_task_ids = [b.task_id for b in request.blocks]
    task_res = await db.execute(
        select(Task).where(Task.user_id == current_user.id, Task.id.in_(requested_task_ids))
    )
    tasks_by_id = {t.id: t for t in task_res.scalars().all()}
    if not tasks_by_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matching tasks found for user",
        )

    new_blocks_data = []
    for item in request.blocks:
        t = tasks_by_id.get(item.task_id)
        if not t:
            continue
        s_at = _to_utc(item.start_at)
        e_at = _to_utc(item.end_at)
        if e_at <= s_at:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Block end_at must be after start_at",
            )
        new_blocks_data.append(
            {
                "task_id": t.id,
                "title": item.title or t.title,
                "start_at": s_at,
                "end_at": e_at,
            }
        )

    if not new_blocks_data:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No valid schedule blocks provided",
        )

    # Load previous confirmed schedule so existing blocks remain intact
    prev_res = await db.execute(
        select(Schedule)
        .options(selectinload(Schedule.blocks))
        .where(Schedule.user_id == current_user.id, Schedule.status == "confirmed")
        .order_by(Schedule.created_at.desc())
        .limit(1)
    )
    prev_sched = prev_res.scalar_one_or_none()
    prev_version = prev_sched.version_number if prev_sched else 0

    new_task_set = {b["task_id"] for b in new_blocks_data}

    active_preserved_res = await db.execute(
        select(Task.id).where(
            Task.user_id == current_user.id,
            Task.status.in_(["inbox", "scheduled", "in_progress", "partially_completed"]),
        )
    )
    active_preserved_task_ids = {row[0] for row in active_preserved_res.all()}

    anchor_date = request.target_date or new_blocks_data[0]["start_at"].date()
    overrides_dict = (
        {
            tid: ov.model_dump()
            for tid, ov in request.reschedule_overrides.items()
        }
        if request.reschedule_overrides
        else None
    )

    outcome = await conflict_resolution_service.resolve_conflicts(
        db=db,
        user=current_user,
        new_blocks_data=new_blocks_data,
        prev_sched=prev_sched,
        active_preserved_task_ids=active_preserved_task_ids,
        replace_existing_for_task=request.replace_existing_for_task,
        anchor_date=anchor_date,
        conflict_strategy=request.conflict_strategy,
        current_time_hhmm=request.current_time_hhmm,
        reschedule_overrides=overrides_dict,
    )

    if outcome.requires_user_choice:
        # Analyze-first behavior: preserve current confirmed schedule untouched until user decides
        existing_schemas: List[ScheduleBlockSchema] = []
        if prev_sched:
            for pb in sorted(prev_sched.blocks, key=lambda b: b.start_at):
                s_u = _to_utc(pb.start_at)
                e_u = _to_utc(pb.end_at)
                existing_schemas.append(
                    ScheduleBlockSchema(
                        id=pb.id,
                        block_type=pb.block_type,
                        reference_id=pb.reference_id,
                        title=pb.title,
                        start_at=s_u,
                        end_at=e_u,
                        duration_minutes=max(1, int((e_u - s_u).total_seconds() // 60)),
                        is_locked=pb.is_locked,
                        metadata={},
                    )
                )
        return ScheduleProposalResponse(
            schedule_id=prev_sched.id if prev_sched else str(uuid.uuid4()),
            version_number=prev_sched.version_number if prev_sched else 0,
            status=prev_sched.status if prev_sched else "proposed",
            start_date=prev_sched.start_date if prev_sched else anchor_date,
            end_date=prev_sched.end_date if prev_sched else anchor_date + timedelta(days=6),
            confidence_score=0.75,
            scheduled_task_count=sum(1 for b in existing_schemas if b.block_type == "TASK_SESSION"),
            unscheduled_task_count=len(outcome.unplaced_displaced_tasks),
            blocks=existing_schemas,
            unscheduled_tasks=outcome.unplaced_displaced_tasks,
            objective_diagnostics={"solver_engine": "Conflict-Analyzer"},
            validation_status="CONFLICT_REQUIRES_CHOICE",
            committed=False,
            requires_user_choice=True,
            conflict_resolution=outcome.plan,
        )

    preserved_blocks = outcome.preserved_blocks
    rescheduled_blocks_data = outcome.rescheduled_blocks_data

    await db.execute(
        update(Schedule)
        .where(Schedule.user_id == current_user.id, Schedule.status == "confirmed")
        .values(status="superseded")
    )

    start_d = min(
        [anchor_date]
        + [nb["start_at"].date() for nb in new_blocks_data]
        + [rb["start_at"].date() for rb in rescheduled_blocks_data]
        + [pb.start_at.date() for pb in preserved_blocks]
    )
    end_d = max(
        [anchor_date + timedelta(days=6)]
        + [nb["end_at"].date() for nb in new_blocks_data]
        + [rb["end_at"].date() for rb in rescheduled_blocks_data]
        + [pb.end_at.date() for pb in preserved_blocks]
    )

    schedule_record = Schedule(
        user_id=current_user.id,
        version_number=prev_version + 1,
        start_date=start_d,
        end_date=end_d,
        status="confirmed",
        solver_score=1.0,
        confidence_score=1.0,
        explanation_json=json.dumps(
            {
                "scheduled": len(preserved_blocks) + len(rescheduled_blocks_data) + len(new_blocks_data),
                "unscheduled": len(outcome.unplaced_displaced_tasks),
                "solver": "Intelligent-Conflict-Rescheduler" if outcome.plan else "Direct-Slot-Commit",
            }
        ),
    )
    db.add(schedule_record)
    await db.flush()

    created_schemas: List[ScheduleBlockSchema] = []
    rescheduled_schemas: List[ScheduleBlockSchema] = []
    for pb in preserved_blocks:
        blk_id = str(uuid.uuid4())
        s_u = _to_utc(pb.start_at)
        e_u = _to_utc(pb.end_at)
        db.add(
            ScheduleBlock(
                id=blk_id,
                schedule_id=schedule_record.id,
                block_type=pb.block_type,
                reference_id=pb.reference_id,
                start_at=s_u,
                end_at=e_u,
                title=pb.title,
                is_locked=pb.is_locked,
            )
        )
        created_schemas.append(
            ScheduleBlockSchema(
                id=blk_id,
                block_type=pb.block_type,
                reference_id=pb.reference_id,
                title=pb.title,
                start_at=s_u,
                end_at=e_u,
                duration_minutes=max(1, int((e_u - s_u).total_seconds() // 60)),
                is_locked=pb.is_locked,
                metadata={},
            )
        )

    for rb in rescheduled_blocks_data:
        blk_id = str(uuid.uuid4())
        db.add(
            ScheduleBlock(
                id=blk_id,
                schedule_id=schedule_record.id,
                block_type="TASK_SESSION",
                reference_id=rb["task_id"],
                start_at=rb["start_at"],
                end_at=rb["end_at"],
                title=rb["title"],
                is_locked=False,
            )
        )
        rb_schema = ScheduleBlockSchema(
            id=blk_id,
            block_type="TASK_SESSION",
            reference_id=rb["task_id"],
            title=rb["title"],
            start_at=rb["start_at"],
            end_at=rb["end_at"],
            duration_minutes=max(1, int((rb["end_at"] - rb["start_at"]).total_seconds() // 60)),
            is_locked=False,
            metadata={"rescheduled_from": rb.get("moved_from_12h")},
        )
        created_schemas.append(rb_schema)
        rescheduled_schemas.append(rb_schema)

    for nb in new_blocks_data:
        blk_id = str(uuid.uuid4())
        db.add(
            ScheduleBlock(
                id=blk_id,
                schedule_id=schedule_record.id,
                block_type="TASK_SESSION",
                reference_id=nb["task_id"],
                start_at=nb["start_at"],
                end_at=nb["end_at"],
                title=nb["title"],
                is_locked=False,
            )
        )
        created_schemas.append(
            ScheduleBlockSchema(
                id=blk_id,
                block_type="TASK_SESSION",
                reference_id=nb["task_id"],
                title=nb["title"],
                start_at=nb["start_at"],
                end_at=nb["end_at"],
                duration_minutes=max(1, int((nb["end_at"] - nb["start_at"]).total_seconds() // 60)),
                is_locked=False,
                metadata={},
            )
        )

    scheduled_ids_to_mark = list(new_task_set | {rb["task_id"] for rb in rescheduled_blocks_data if rb.get("task_id")})
    if scheduled_ids_to_mark:
        await db.execute(
            update(Task)
            .where(
                Task.user_id == current_user.id,
                Task.id.in_(scheduled_ids_to_mark),
                Task.status.in_(["inbox", "partially_completed"]),
            )
            .values(status="scheduled")
        )

    if outcome.unplaced_task_ids:
        await db.execute(
            update(Task)
            .where(
                Task.user_id == current_user.id,
                Task.id.in_(outcome.unplaced_task_ids),
                Task.status == "scheduled",
            )
            .values(status="inbox")
        )

    await db.commit()
    await db.refresh(schedule_record)

    created_schemas.sort(key=lambda b: b.start_at)
    task_session_count = sum(1 for b in created_schemas if b.block_type == "TASK_SESSION")

    if outcome.plan is not None:
        outcome.plan.rescheduled_blocks = rescheduled_schemas

    return ScheduleProposalResponse(
        schedule_id=schedule_record.id,
        version_number=schedule_record.version_number,
        status="confirmed",
        start_date=schedule_record.start_date,
        end_date=schedule_record.end_date,
        confidence_score=1.0,
        scheduled_task_count=task_session_count,
        unscheduled_task_count=len(outcome.unplaced_displaced_tasks),
        blocks=created_schemas,
        unscheduled_tasks=outcome.unplaced_displaced_tasks,
        objective_diagnostics={
            "solver_engine": "Intelligent-Conflict-Rescheduler" if outcome.plan else "Direct-Slot-Commit",
            "rescheduled_count": len(rescheduled_schemas),
        },
        validation_status="VALID",
        committed=True,
        requires_user_choice=False,
        conflict_resolution=outcome.plan,
    )
