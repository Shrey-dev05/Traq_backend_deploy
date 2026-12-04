from datetime import date, timedelta
from typing import Optional
from fastapi import APIRouter, Depends, Query, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user
from app.schemas.availability import AvailabilityResponse
from app.services.availability_service import availability_engine

router = APIRouter()

@router.get(
    "",
    response_model=AvailabilityResponse,
    summary="Calculate available free intervals and capacity by day or week"
)
async def get_availability(
    start_date: date = Query(default_factory=date.today),
    end_date: Optional[date] = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Calculates interval-based availability:
    - Merges sleep windows, routines, and fixed appointments without double-counting.
    - Preserves daily recovery and transition buffers.
    - Calculates usable work focus minutes and returns explainable capacity summaries.
    """
    if end_date is None:
        end_date = start_date + timedelta(days=6)  # Default 7-day week view

    if end_date < start_date:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="end_date must be on or after start_date"
        )
    
    if (end_date - start_date).days > 31:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum availability query window is 31 days"
        )

    response = await availability_engine.calculate_range_availability(
        db=db,
        user=current_user,
        start_date=start_date,
        end_date=end_date
    )
    return response
