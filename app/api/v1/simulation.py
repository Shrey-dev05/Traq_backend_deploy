from typing import Optional
from datetime import date
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user
from app.schemas.simulation import (
    WhatIfSimulationRequest,
    WhatIfSimulationResponse,
    WhatIfApplyRequest,
    WhatIfApplyResponse,
    BurnoutCheckResponse,
    BurnoutRebalanceRequest,
    BurnoutRebalanceResponse,
)
from app.services.simulation_service import simulation_service
from app.services.burnout_guard_service import burnout_guard_service

router = APIRouter()

# --- What-If Scheduling Simulation Endpoints ---

@router.post(
    "/what-if",
    response_model=WhatIfSimulationResponse,
    summary="Evaluate hypothetical scenario in isolated sandbox with zero active schedule side effects"
)
async def run_what_if_simulation(
    request: WhatIfSimulationRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    return await simulation_service.run_what_if_simulation(
        db=db,
        user=current_user,
        req=request
    )

@router.post(
    "/what-if/apply",
    response_model=WhatIfApplyResponse,
    summary="Promote verified sandbox scenario to confirmed schedule version"
)
async def apply_simulation_scenario(
    request: WhatIfApplyRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        return await simulation_service.apply_simulation(
            db=db,
            user=current_user,
            req=request
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

# --- Burnout Guard & Load Balancer Endpoints ---

@router.get(
    "/burnout/check",
    response_model=BurnoutCheckResponse,
    summary="Inspect daily and weekly cognitive workload against sustainability limits"
)
async def check_burnout_risk(
    start_date: Optional[date] = None,
    days_count: int = 7,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    return await burnout_guard_service.evaluate_burnout_risk(
        db=db,
        user=current_user,
        start_date=start_date,
        days_count=days_count
    )

@router.post(
    "/burnout/rebalance",
    response_model=BurnoutRebalanceResponse,
    summary="Apply automated workload rebalancing (defer low priority, insert restorative buffer)"
)
async def rebalance_workload(
    request: BurnoutRebalanceRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        return await burnout_guard_service.rebalance_schedule(
            db=db,
            user=current_user,
            target_date=request.target_date,
            strategy=request.strategy
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
