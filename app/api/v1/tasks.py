from datetime import datetime, timezone
from typing import List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, update

from app.db.session import get_db
from app.models.user import User
from app.models.task import Task
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task_backlog import TaskBacklog
from app.api.deps import get_current_user
from app.schemas.task import (
    TaskCreate,
    TaskUpdate,
    TaskResponse,
    TaskChecklistItem,
    TaskSubtaskCreateRequest,
    TaskExtractionRequest,
    TaskExtractedAttributes,
    TaskBreakdownResponse,
    TaskStatus,
    TaskCategory,
    TaskPriority,
)
from app.services.task_service import task_service
from app.ai.groq_service import GroqConfigurationError, GroqProviderError
from app.ai.task_understanding import task_understanding_service

router = APIRouter()


async def _validate_user_dependencies(
    db: AsyncSession,
    user_id: str,
    dep_ids: List[str],
    self_task_id: Optional[str] = None,
) -> List[str]:
    if not dep_ids:
        return []
    deduped = list(dict.fromkeys(d for d in dep_ids if d))
    if self_task_id and self_task_id in deduped:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A task cannot depend on itself.",
        )
    res = await db.execute(
        select(Task.id).where(Task.user_id == user_id, Task.id.in_(deduped))
    )
    owned = {row[0] for row in res.all()}
    if len(owned) != len(deduped):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="One or more prerequisite tasks do not exist.",
        )
    return deduped


async def _cleanup_task_references(
    db: AsyncSession,
    user_id: str,
    task_id: str,
    delete_backlog: bool = False,
) -> None:
    user_sched_ids_res = await db.execute(
        select(Schedule.id).where(Schedule.user_id == user_id)
    )
    user_sched_ids = [row[0] for row in user_sched_ids_res.all()]
    if user_sched_ids:
        await db.execute(
            delete(ScheduleBlock).where(
                ScheduleBlock.schedule_id.in_(user_sched_ids),
                ScheduleBlock.reference_id == task_id,
            )
        )
    if delete_backlog:
        await db.execute(
            delete(TaskBacklog).where(
                TaskBacklog.user_id == user_id,
                TaskBacklog.task_id == task_id,
            )
        )
    else:
        await db.execute(
            update(TaskBacklog)
            .where(TaskBacklog.user_id == user_id, TaskBacklog.task_id == task_id)
            .values(is_archived=True)
        )

@router.get(
    "",
    response_model=List[TaskResponse],
    summary="List active tasks for current user"
)
async def list_tasks(
    status_filter: Optional[TaskStatus] = Query(None, alias="status"),
    category: Optional[TaskCategory] = None,
    priority: Optional[TaskPriority] = None,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    query = select(Task).where(Task.user_id == current_user.id)
    if status_filter:
        query = query.where(Task.status == status_filter.value)
    if category:
        query = query.where(Task.category == category.value)
    if priority:
        query = query.where(Task.priority == priority.value)
    query = query.order_by(Task.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return result.scalars().all()

@router.post(
    "",
    response_model=TaskResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new task with validated attributes"
)
async def create_task(
    task_in: TaskCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    idem_key = (task_in.idempotency_key or "").strip() or None
    if idem_key:
        existing_res = await db.execute(
            select(Task).where(
                Task.user_id == current_user.id,
                Task.idempotency_key == idem_key,
            )
        )
        existing_task = existing_res.scalar_one_or_none()
        if existing_task:
            return existing_task

    validated_deps = await _validate_user_dependencies(db, current_user.id, task_in.dependencies)
    new_task = Task(
        user_id=current_user.id,
        idempotency_key=idem_key,
        title=task_in.title,
        description=task_in.description,
        category=task_in.category.value,
        priority=task_in.priority.value,
        cognitive_load=task_in.cognitive_load.value,
        estimated_duration=task_in.estimated_duration,
        remaining_effort=task_in.estimated_duration,
        deadline=task_in.deadline,
        splittable=task_in.splittable,
        min_session_duration=task_in.min_session_duration,
        preferred_window=task_in.preferred_window.value,
        status="inbox"
    )
    new_task.dependencies = validated_deps
    new_task.subtasks = [s.model_dump() for s in task_in.subtasks]

    db.add(new_task)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        if idem_key:
            dup_res = await db.execute(
                select(Task).where(
                    Task.user_id == current_user.id,
                    Task.idempotency_key == idem_key,
                )
            )
            dup_task = dup_res.scalar_one_or_none()
            if dup_task:
                return dup_task
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Task creation conflicted with an existing record.",
        )
    await db.refresh(new_task)
    return new_task

@router.post(
    "/extract-from-text",
    response_model=TaskExtractedAttributes,
    summary="Extract structured task attributes from natural text or voice"
)
async def extract_task_from_text(
    request: TaskExtractionRequest,
    current_user: User = Depends(get_current_user)
):
    if request.use_ai:
        try:
            ai_res = await task_understanding_service.understand_task(
                text=request.text,
                reference_datetime=request.reference_datetime,
                timezone_name=current_user.timezone or "UTC",
                user_id=current_user.id,
            )
            return TaskExtractedAttributes(
                title=ai_res.task_name,
                description=ai_res.description,
                category=ai_res.category,
                priority=ai_res.mapped_priority,
                cognitive_load=ai_res.mapped_cognitive_load,
                estimated_duration=ai_res.duration_minutes or 60,
                deadline=ai_res.deadline,
                preferred_window=ai_res.preferred_window,
                confidence=0.75 if ai_res.unknown_fields else 0.95,
                unknown_fields=ai_res.unknown_fields,
            )
        except GroqConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except GroqProviderError as exc:
            headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
            raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)

    return task_service.extract_task_attributes(request.text, request.reference_datetime)

@router.get(
    "/{id}",
    response_model=TaskResponse,
    summary="Get single task details"
)
async def get_task(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Task).where(Task.id == id, Task.user_id == current_user.id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found or not accessible"
        )
    return task

@router.put(
    "/{id}",
    response_model=TaskResponse,
    summary="Update task properties"
)
async def update_task(
    id: str,
    task_in: TaskUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Task).where(Task.id == id, Task.user_id == current_user.id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found or not accessible"
        )
    
    nullable_fields = {"description", "deadline"}
    update_data = task_in.model_dump(exclude_unset=True)
    for field, val in update_data.items():
        if val is None and field not in nullable_fields:
            continue
        if field == "dependencies":
            task.dependencies = await _validate_user_dependencies(db, current_user.id, val or [], self_task_id=task.id)
        elif field == "subtasks":
            task.subtasks = val or []
        elif hasattr(task, field):
            setattr(task, field, val.value if hasattr(val, "value") else val)

    if task.status in ("completed", "cancelled"):
        task.remaining_effort = 0
        if task.status == "completed" and task.completed_at is None:
            task.completed_at = datetime.now(timezone.utc)
        await _cleanup_task_references(db, current_user.id, task.id, delete_backlog=False)

    await db.commit()
    await db.refresh(task)
    return task

@router.post(
    "/{id}/subtasks",
    response_model=TaskResponse,
    summary="Add a checklist subtask inside a task"
)
async def add_task_subtask(
    id: str,
    body: TaskSubtaskCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Task).where(Task.id == id, Task.user_id == current_user.id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")

    items = task.subtasks
    items.append({"id": str(uuid.uuid4()), "title": body.title.strip(), "is_completed": False})
    task.subtasks = items
    await db.commit()
    await db.refresh(task)
    return task

@router.patch(
    "/{id}/subtasks/{subtask_id}",
    response_model=TaskResponse,
    summary="Toggle completion state of a checklist subtask inside a task"
)
async def toggle_task_subtask(
    id: str,
    subtask_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Task).where(Task.id == id, Task.user_id == current_user.id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")

    items = task.subtasks
    matched = False
    for item in items:
        if item["id"] == subtask_id:
            item["is_completed"] = not item["is_completed"]
            matched = True
            break
    if not matched:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subtask not found")

    task.subtasks = items
    await db.commit()
    await db.refresh(task)
    return task

@router.delete(
    "/{id}/subtasks/{subtask_id}",
    response_model=TaskResponse,
    summary="Delete a checklist subtask inside a task"
)
async def delete_task_subtask(
    id: str,
    subtask_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Task).where(Task.id == id, Task.user_id == current_user.id))
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")

    existing_items = task.subtasks
    items = [item for item in existing_items if item["id"] != subtask_id]
    if len(items) == len(existing_items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subtask not found")
    task.subtasks = items
    await db.commit()
    await db.refresh(task)
    return task

@router.post(
    "/{id}/suggest-breakdown",
    response_model=TaskBreakdownResponse,
    summary="Generate suggested subtasks for a large task"
)
async def suggest_task_breakdown(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Task).where(Task.id == id, Task.user_id == current_user.id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found"
        )
    return task_service.suggest_subtask_breakdown(task)

@router.post(
    "/{id}/apply-breakdown",
    response_model=List[TaskResponse],
    summary="Approve and activate suggested subtasks"
)
async def apply_task_breakdown(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Task).where(Task.id == id, Task.user_id == current_user.id)
    )
    parent_task = result.scalar_one_or_none()
    if not parent_task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found"
        )

    if parent_task.status in ("completed", "cancelled"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot break down an already completed or cancelled task.",
        )

    breakdown = task_service.suggest_subtask_breakdown(parent_task)
    if len(breakdown.suggested_subtasks) <= 1 and (parent_task.remaining_effort or parent_task.estimated_duration) < 90:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Task duration is already optimal for a single work session.",
        )

    created_subtasks: List[Task] = []
    created_ids: List[str] = []

    for idx, sub in enumerate(breakdown.suggested_subtasks):
        dep_id = [created_ids[sub.prerequisite_index]] if sub.prerequisite_index is not None and sub.prerequisite_index < len(created_ids) else []
        child = Task(
            user_id=current_user.id,
            title=sub.title,
            category=parent_task.category,
            priority=parent_task.priority,
            cognitive_load=sub.cognitive_load.value,
            estimated_duration=sub.duration_minutes,
            remaining_effort=sub.duration_minutes,
            deadline=parent_task.deadline,
            splittable=False,
            min_session_duration=max(15, min(240, sub.duration_minutes)),
            preferred_window=sub.preferred_window.value,
            status="inbox"
        )
        child.dependencies = dep_id
        db.add(child)
        await db.flush()
        created_ids.append(child.id)
        created_subtasks.append(child)

    # Archive parent task & clean active schedule blocks / backlog links
    parent_task.status = "completed"
    parent_task.remaining_effort = 0
    parent_task.completed_at = parent_task.completed_at or datetime.now(timezone.utc)
    await _cleanup_task_references(db, current_user.id, parent_task.id, delete_backlog=False)
    await db.commit()
    for child in created_subtasks:
        await db.refresh(child)

    return created_subtasks

@router.delete(
    "/{id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete or archive task"
)
async def delete_task(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Task).where(Task.id == id, Task.user_id == current_user.id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found"
        )
    await _cleanup_task_references(db, current_user.id, id, delete_backlog=True)
    await db.delete(task)
    await db.commit()
    return None
