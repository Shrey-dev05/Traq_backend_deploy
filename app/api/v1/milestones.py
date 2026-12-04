from datetime import date, datetime, timedelta, timezone
from typing import List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.milestone import Milestone
from app.models.user import User
from app.schemas.milestone import (
    MilestoneCreate,
    MilestoneHorizon,
    MilestoneResponse,
    MilestoneUpdate,
)

router = APIRouter()


def _user_local_today(tz_name: Optional[str]) -> date:
    try:
        tz = ZoneInfo((tz_name or "").strip() or "UTC")
        return datetime.now(timezone.utc).astimezone(tz).date()
    except (ZoneInfoNotFoundError, Exception):
        return datetime.now(timezone.utc).date()


def _default_target_date(horizon: MilestoneHorizon, tz_name: Optional[str] = None) -> date:
    today = _user_local_today(tz_name)
    if horizon == MilestoneHorizon.WEEK:
        # End of current week (Sunday) or +7 days
        days_left = (6 - today.weekday()) % 7
        return today + timedelta(days=days_left if days_left > 0 else 7)
    if horizon == MilestoneHorizon.MONTH:
        return today + timedelta(days=30)
    if horizon == MilestoneHorizon.THREE_MONTHS:
        return today + timedelta(days=90)
    if horizon == MilestoneHorizon.SIX_MONTHS:
        return today + timedelta(days=180)
    return today + timedelta(days=365)


@router.get(
    "",
    response_model=List[MilestoneResponse],
    summary="List milestones across weekly, monthly, 3-month, 6-month, and yearly horizons",
)
async def list_milestones(
    horizon: Optional[MilestoneHorizon] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Milestone).where(Milestone.user_id == current_user.id)
    if horizon is not None:
        stmt = stmt.where(Milestone.horizon == horizon.value)
    stmt = stmt.order_by(Milestone.is_completed.asc(), Milestone.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(stmt)
    return list(result.scalars().all())


@router.post(
    "",
    response_model=MilestoneResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new weekly, monthly, 3-month, 6-month, or yearly milestone",
)
async def create_milestone(
    payload: MilestoneCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_title = payload.title.strip()
    if not clean_title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Milestone title cannot be blank",
        )

    milestone = Milestone(
        user_id=current_user.id,
        title=clean_title,
        description=payload.description.strip() if payload.description else None,
        horizon=payload.horizon.value,
        category=payload.category.value,
        target_date=payload.target_date or _default_target_date(payload.horizon, current_user.timezone),
        is_completed=False,
    )
    db.add(milestone)
    await db.commit()
    await db.refresh(milestone)
    return milestone


@router.put(
    "/{milestone_id}",
    response_model=MilestoneResponse,
    summary="Update a milestone or toggle its completion status",
)
async def update_milestone(
    milestone_id: str,
    payload: MilestoneUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    res = await db.execute(
        select(Milestone).where(
            Milestone.id == milestone_id,
            Milestone.user_id == current_user.id,
        )
    )
    milestone = res.scalar_one_or_none()
    if not milestone:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Milestone not found",
        )

    if payload.title is not None:
        clean_title = payload.title.strip()
        if not clean_title:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Milestone title cannot be blank",
            )
        milestone.title = clean_title
    if payload.description is not None:
        milestone.description = payload.description.strip() or None
    if payload.horizon is not None:
        milestone.horizon = payload.horizon.value
    if payload.category is not None:
        milestone.category = payload.category.value
    if payload.target_date is not None:
        milestone.target_date = payload.target_date
    if payload.is_completed is not None:
        was_completed = bool(milestone.is_completed)
        milestone.is_completed = payload.is_completed
        if payload.is_completed and not was_completed:
            milestone.completed_at = datetime.now(timezone.utc)
        elif not payload.is_completed:
            milestone.completed_at = None

    milestone.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(milestone)
    return milestone


@router.delete(
    "/{milestone_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a milestone",
)
async def delete_milestone(
    milestone_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    res = await db.execute(
        select(Milestone).where(
            Milestone.id == milestone_id,
            Milestone.user_id == current_user.id,
        )
    )
    milestone = res.scalar_one_or_none()
    if not milestone:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Milestone not found",
        )

    await db.delete(milestone)
    await db.commit()
