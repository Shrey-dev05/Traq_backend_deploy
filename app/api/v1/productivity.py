from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.ai.groq_service import GroqConfigurationError, GroqProviderError
from app.db.session import get_db
from app.models.user import User
from app.models.task import Task
from app.api.deps import get_current_user
from app.productivity.user_profile import user_personalization_service
from app.schemas.productivity import (
    FocusWindowBlock,
    ProductivityProfileResponse,
    ProductivityProfileUpdateRequest,
    CalibratedTaskResponse,
    PostponementDiagnostic,
    PostponementRemedyRequest,
    PostponementRemedyResponse,
    ProductivityPredictionsResponse,
    ProductivityFeedbackRequest,
    ProductivityFeedbackResponse,
)
from app.services.calibration_service import calibration_service
from app.services.postponement_service import postponement_service

router = APIRouter()

@router.get(
    "/profile",
    response_model=ProductivityProfileResponse,
    summary="Get user productivity profile, chronotype, energy windows, and accuracy calibration"
)
async def get_productivity_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    profile = await calibration_service.get_or_create_profile(db, current_user)
    summary = calibration_service.generate_accuracy_summary(profile)

    return ProductivityProfileResponse(
        id=profile.id,
        user_id=profile.user_id,
        chronotype=profile.chronotype,
        energy_peak_start=profile.energy_peak_start,
        energy_peak_end=profile.energy_peak_end,
        focus_windows=[FocusWindowBlock(**blk) for blk in profile.focus_windows],
        afternoon_dip_start=profile.afternoon_dip_start,
        afternoon_dip_end=profile.afternoon_dip_end,
        estimation_bias_ratio=profile.estimation_bias_ratio,
        deep_work_bias_ratio=profile.deep_work_bias_ratio,
        shallow_work_bias_ratio=profile.shallow_work_bias_ratio,
        tasks_completed_count=profile.tasks_completed_count,
        tasks_postponed_count=profile.tasks_postponed_count,
        total_minutes_logged=profile.total_minutes_logged,
        hourly_completion_heatmap=profile.heatmap,
        accuracy_summary=summary
    )

@router.put(
    "/profile",
    response_model=ProductivityProfileResponse,
    summary="Update chronotype or custom energy windows"
)
async def update_productivity_profile(
    request: ProductivityProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        profile = await calibration_service.update_profile(db, current_user, request)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    summary = calibration_service.generate_accuracy_summary(profile)

    return ProductivityProfileResponse(
        id=profile.id,
        user_id=profile.user_id,
        chronotype=profile.chronotype,
        energy_peak_start=profile.energy_peak_start,
        energy_peak_end=profile.energy_peak_end,
        focus_windows=[FocusWindowBlock(**blk) for blk in profile.focus_windows],
        afternoon_dip_start=profile.afternoon_dip_start,
        afternoon_dip_end=profile.afternoon_dip_end,
        estimation_bias_ratio=profile.estimation_bias_ratio,
        deep_work_bias_ratio=profile.deep_work_bias_ratio,
        shallow_work_bias_ratio=profile.shallow_work_bias_ratio,
        tasks_completed_count=profile.tasks_completed_count,
        tasks_postponed_count=profile.tasks_postponed_count,
        total_minutes_logged=profile.total_minutes_logged,
        hourly_completion_heatmap=profile.heatmap,
        accuracy_summary=summary
    )

@router.post(
    "/recalibrate",
    response_model=ProductivityProfileResponse,
    summary="Recompute estimation bias factors from historical completed sessions"
)
async def recalibrate_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    profile = await calibration_service.recalibrate_from_history(db, current_user)
    summary = calibration_service.generate_accuracy_summary(profile)

    return ProductivityProfileResponse(
        id=profile.id,
        user_id=profile.user_id,
        chronotype=profile.chronotype,
        energy_peak_start=profile.energy_peak_start,
        energy_peak_end=profile.energy_peak_end,
        focus_windows=[FocusWindowBlock(**blk) for blk in profile.focus_windows],
        afternoon_dip_start=profile.afternoon_dip_start,
        afternoon_dip_end=profile.afternoon_dip_end,
        estimation_bias_ratio=profile.estimation_bias_ratio,
        deep_work_bias_ratio=profile.deep_work_bias_ratio,
        shallow_work_bias_ratio=profile.shallow_work_bias_ratio,
        tasks_completed_count=profile.tasks_completed_count,
        tasks_postponed_count=profile.tasks_postponed_count,
        total_minutes_logged=profile.total_minutes_logged,
        hourly_completion_heatmap=profile.heatmap,
        accuracy_summary=summary
    )

@router.get(
    "/calibrate-task/{task_id}",
    response_model=CalibratedTaskResponse,
    summary="Get calibrated duration and recommended energy window for a task"
)
async def calibrate_task(
    task_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    res = await db.execute(select(Task).where(Task.id == task_id, Task.user_id == current_user.id))
    task = res.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")

    return await calibration_service.calibrate_task(db, current_user, task)

@router.get(
    "/postponement-diagnostics",
    response_model=List[PostponementDiagnostic],
    summary="Analyze deferred and carried-over tasks to diagnose friction factors"
)
async def get_postponement_diagnostics(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    return await postponement_service.diagnose_postponed_tasks(db, current_user)

@router.post(
    "/postponement-remedy",
    response_model=PostponementRemedyResponse,
    summary="Apply actionable remedy to overcome task postponement (decomposition, rescheduling, demotion)"
)
async def apply_postponement_remedy(
    request: PostponementRemedyRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        return await postponement_service.apply_remedy(
            db=db,
            user=current_user,
            task_id=request.task_id,
            remedy_type=request.remedy_type
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get(
    "/predictions",
    response_model=ProductivityPredictionsResponse,
    summary="Get empirical duration bias predictions, learned category windows, and workload realism"
)
async def get_productivity_predictions(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    snapshot = await user_personalization_service.get_personalization_snapshot(db, current_user)
    return ProductivityPredictionsResponse(**snapshot)


@router.post(
    "/feedback",
    response_model=ProductivityFeedbackResponse,
    summary="Interpret user productivity or postponement feedback via Groq and update insights"
)
async def submit_productivity_feedback(
    request: ProductivityFeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        res = await user_personalization_service.interpret_user_feedback(
            db=db,
            user=current_user,
            feedback_text=request.feedback_text,
            task_id=request.task_id,
        )
        return ProductivityFeedbackResponse(**res)
    except GroqConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except GroqProviderError as exc:
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)
