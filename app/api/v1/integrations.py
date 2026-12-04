from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import get_db
from app.models.user import User
from app.api.deps import get_current_user
from app.schemas.integrations import (
    MultimodalIntakeRequest,
    MultimodalIntakeResponse,
    MultimodalCommitRequest,
    MultimodalCommitResponse,
    CalendarConnectionRequest,
    CalendarConnectionResponse,
    CalendarSyncTriggerRequest,
    CalendarSyncResponse,
)
from app.services.multimodal_service import multimodal_service
from app.services.calendar_sync_service import calendar_sync_service

router = APIRouter()

# --- Multimodal OCR / Timetable Endpoints ---

@router.post(
    "/multimodal/intake",
    response_model=MultimodalIntakeResponse,
    summary="Process timetable image or document text into structured schedule items"
)
async def process_multimodal_intake(
    request: MultimodalIntakeRequest,
    current_user: User = Depends(get_current_user)
):
    try:
        return await multimodal_service.process_intake(
            request_text=request.raw_text,
            image_base64=request.image_base64,
            doc_type=request.document_type
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        )

@router.post(
    "/multimodal/commit",
    response_model=MultimodalCommitResponse,
    summary="Commit reviewed schedule items into recurring routines, commitments, or tasks"
)
async def commit_multimodal_items(
    request: MultimodalCommitRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        return await multimodal_service.commit_extracted_items(
            db=db,
            user=current_user,
            items=request.items,
            activate_as_routines=request.activate_as_routines,
            create_commitments=request.create_commitments
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        )

# --- External Calendar Sync Endpoints ---

@router.post(
    "/calendar/connect",
    response_model=CalendarConnectionResponse,
    summary="Connect external calendar provider (Google Calendar, iCal) with permission boundary"
)
async def connect_external_calendar(
    request: CalendarConnectionRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    conn = await calendar_sync_service.connect_calendar(db, current_user, request)
    return CalendarConnectionResponse(
        id=conn.id,
        provider=conn.provider,
        account_email=conn.account_email,
        sync_enabled=conn.sync_enabled,
        sync_mode=conn.sync_mode,
        last_synced_at=conn.last_synced_at
    )

@router.get(
    "/calendar/connections",
    response_model=List[CalendarConnectionResponse],
    summary="List active external calendar connections"
)
async def get_calendar_connections(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    conns = await calendar_sync_service.get_connections(db, current_user)
    return [
        CalendarConnectionResponse(
            id=c.id,
            provider=c.provider,
            account_email=c.account_email,
            sync_enabled=c.sync_enabled,
            sync_mode=c.sync_mode,
            last_synced_at=c.last_synced_at
        )
        for c in conns
    ]

@router.post(
    "/calendar/sync",
    response_model=CalendarSyncResponse,
    summary="Execute two-way calendar sync, import commitments, and detect schedule collisions"
)
async def trigger_calendar_sync(
    request: CalendarSyncTriggerRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    if request.mock_external_events and settings.ENVIRONMENT.strip().lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Synthetic mock calendar events are disabled in production.",
        )
    return await calendar_sync_service.sync_calendar(
        db=db,
        user=current_user,
        connection_id=request.connection_id,
        mock_external_events=request.mock_external_events,
        direction=request.direction
    )
