from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user
from app.schemas.lifecycle import (
    TaskProgressUpdateRequest,
    TaskProgressResponse,
)
from app.services.lifecycle_service import lifecycle_service

router = APIRouter()

@router.post(
    "/{id}/progress",
    response_model=TaskProgressResponse,
    summary="Record task session progress (Completed, Partial, Missed, Blocked)"
)
async def record_task_progress_endpoint(
    id: str,
    request: TaskProgressUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Core Lifecycle Handler:
    - Retains stable Task ID across partial sessions.
    - Allocates to daily buffer if capacity permits.
    - Routes overflow to persistent Task Memory if buffer is exhausted.
    - Records blocker reasons and excludes blocked tasks from automated rescheduling.
    """
    try:
        response = await lifecycle_service.record_task_progress(
            db=db,
            user=current_user,
            task_id=id,
            request=request
        )
        return response
    except ValueError as e:
        msg = str(e)
        code = status.HTTP_404_NOT_FOUND if "not found" in msg.lower() else status.HTTP_409_CONFLICT
        raise HTTPException(
            status_code=code,
            detail=msg
        )
