from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.db.session import get_db
from app.models.user import User
from app.models.routine import RoutineItem
from app.api.deps import get_current_user
from app.schemas.routine import (
    RoutineExtractionRequest,
    RoutineExtractionResponse,
    RoutineItemCreate,
    RoutineItemResponse,
    BatchRoutineActivationRequest,
)
from app.services.ai_routine_service import routine_extractor
from app.ai.groq_service import GroqConfigurationError, GroqProviderError
from app.ai.task_understanding import task_understanding_service

router = APIRouter()

@router.post(
    "/extract-from-text",
    response_model=RoutineExtractionResponse,
    summary="Extract structured routines and commitments from natural language"
)
async def extract_routines_from_text(
    request: RoutineExtractionRequest,
    current_user: User = Depends(get_current_user)
):
    """
    Parses natural language describing a user's day or weekly habits.
    Extracts wake/sleep, work, meals, chores, gym, and commute blocks.
    Identifies ambiguities and returns targeted follow-up questions.
    """
    tz = request.timezone or current_user.timezone or "UTC"
    if request.use_ai:
        try:
            return await task_understanding_service.parse_routine(
                request.text,
                timezone_name=tz,
                user_id=current_user.id,
            )
        except GroqConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except GroqProviderError as exc:
            headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
            raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)
    result = routine_extractor.extract_routines(request.text, timezone=tz)
    return result

@router.get(
    "",
    response_model=List[RoutineItemResponse],
    summary="List active recurring routines for the authenticated user"
)
async def list_routines(
    day_of_week: Optional[int] = Query(default=None, ge=0, le=6),
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    query = select(RoutineItem).where(RoutineItem.user_id == current_user.id)
    if day_of_week is not None:
        query = query.where(
            (RoutineItem.day_of_week == day_of_week) | (RoutineItem.day_of_week.is_(None))
        )
    query = query.order_by(RoutineItem.start_time).limit(limit).offset(offset)
    result = await db.execute(query)
    return result.scalars().all()

@router.post(
    "",
    response_model=RoutineItemResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a single routine item"
)
async def create_routine(
    item_in: RoutineItemCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    eff_flex = (
        item_in.routine_type.value
        if item_in.flexibility.value == "FIXED" and item_in.routine_type.value != "FIXED"
        else item_in.flexibility.value
    )
    routine = RoutineItem(
        user_id=current_user.id,
        name=item_in.name,
        day_of_week=item_in.day_of_week,
        start_time=item_in.start_time,
        end_time=item_in.end_time,
        flexibility=eff_flex,
        is_protected=item_in.is_protected
    )
    db.add(routine)
    await db.commit()
    await db.refresh(routine)
    return routine

@router.post(
    "/batch-activate",
    response_model=List[RoutineItemResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Confirm and batch-activate extracted routines"
)
async def batch_activate_routines(
    request: BatchRoutineActivationRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Persists user-confirmed routine items into the database.
    Optionally replaces previous routine items atomically in a single transaction.
    """
    existing_keys: set[tuple[str, Optional[int], str, str]] = set()
    if request.replace_existing:
        await db.execute(
            delete(RoutineItem).where(RoutineItem.user_id == current_user.id)
        )
    else:
        existing_res = await db.execute(
            select(RoutineItem).where(RoutineItem.user_id == current_user.id)
        )
        for ex in existing_res.scalars().all():
            existing_keys.add((ex.name.strip().lower(), ex.day_of_week, ex.start_time, ex.end_time))

    new_items: List[RoutineItem] = []
    for item in request.items:
        dedup_key = (item.name.strip().lower(), item.day_of_week, item.start_time, item.end_time)
        if dedup_key in existing_keys:
            continue
        existing_keys.add(dedup_key)
        eff_flex = (
            item.routine_type.value
            if item.flexibility.value == "FIXED" and item.routine_type.value != "FIXED"
            else item.flexibility.value
        )
        routine = RoutineItem(
            user_id=current_user.id,
            name=item.name,
            day_of_week=item.day_of_week,
            start_time=item.start_time,
            end_time=item.end_time,
            flexibility=eff_flex,
            is_protected=item.is_protected
        )
        db.add(routine)
        new_items.append(routine)

    await db.commit()
    for item in new_items:
        await db.refresh(item)

    return new_items

@router.delete(
    "/{id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a routine item"
)
async def delete_routine(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(RoutineItem).where(RoutineItem.id == id, RoutineItem.user_id == current_user.id)
    )
    routine = result.scalar_one_or_none()
    if not routine:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Routine item not found or not owned by user"
        )
    
    await db.delete(routine)
    await db.commit()
    return None
