from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.session import get_db
from app.models.user import User
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.api.deps import get_current_user
from app.schemas.lifecycle import (
    TaskMemoryBacklogItem,
    SundayRecoveryPlanResponse,
)
from app.services.sunday_recovery_service import sunday_recovery_service

router = APIRouter()

@router.get(
    "",
    response_model=List[TaskMemoryBacklogItem],
    summary="List persistent backlog items in Task Memory"
)
async def list_task_memory(
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    query = (
        select(TaskBacklog, Task)
        .join(Task, TaskBacklog.task_id == Task.id)
        .where(
            TaskBacklog.user_id == current_user.id,
            TaskBacklog.is_archived.is_(False),
            Task.status.notin_(["completed", "cancelled"]),
        )
        .order_by(TaskBacklog.carryover_count.desc(), Task.created_at)
        .limit(limit)
        .offset(offset)
    )
    res = await db.execute(query)
    rows = res.all()

    items: List[TaskMemoryBacklogItem] = []
    for bl, t in rows:
        items.append(TaskMemoryBacklogItem(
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
        ))
    return items

@router.post(
    "/saturday-review",
    response_model=SundayRecoveryPlanResponse,
    summary="Execute Saturday Review & Sunday Recovery Plan"
)
async def saturday_review(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Executes Saturday weekly catch-up algorithm:
    - Gathers unfinished Mon-Sat work.
    - Evaluates Sunday net capacity.
    - Ranks and schedules catch-up items.
    - Preserves overflow without force-fitting.
    """
    return await sunday_recovery_service.generate_sunday_recovery_plan(
        db=db, user=current_user
    )

@router.delete(
    "/{id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Archive or dismiss a backlog item"
)
async def dismiss_backlog_item(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    res = await db.execute(
        select(TaskBacklog).where(
            TaskBacklog.id == id,
            TaskBacklog.user_id == current_user.id
        )
    )
    item = res.scalar_one_or_none()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Backlog item not found"
        )
    item.is_archived = True
    await db.commit()
    return None
