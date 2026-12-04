from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.groq_service import GroqConfigurationError, GroqProviderError
from app.ai.voice_service import QUICK_REMINDER_STT_PROMPT, VoiceService, VoiceValidationError, voice_service
from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.routine import RoutineItem
from app.models.user import User
from app.schemas.reminder import (
    ReminderCompleteRequest,
    ReminderConvertToTaskRequest,
    ReminderConvertToTaskResponse,
    ReminderCreateRequest,
    ReminderDeliverySyncRequest,
    ReminderDismissRequest,
    ReminderFilterSection,
    ReminderListResponse,
    ReminderParseProposal,
    ReminderParseRequest,
    ReminderResponse,
    ReminderSnoozeRequest,
    ReminderUpdateRequest,
)
from app.services.notification_delivery import notification_delivery_service
from app.services.reminder_parser import reminder_parser_service
from app.services.reminder_service import reminder_service

router = APIRouter()


async def _resolve_morning_default(db: AsyncSession, user: User) -> Optional[str]:
    """Use configured morning focus/wake routine if explicitly available; else return None."""
    pref = user.preferences
    if pref and pref.default_sleep_end:
        try:
            wh, wm = map(int, pref.default_sleep_end.split(":"))
            # Add 60m after configured wake time (if different from untouched stock default or if user customized routines)
            rt_res = await db.execute(select(RoutineItem.id).where(RoutineItem.user_id == user.id).limit(1))
            if rt_res.scalar_one_or_none() is not None:
                tot = min(11 * 60 + 45, wh * 60 + wm + 60)
                return f"{tot // 60:02d}:{tot % 60:02d}"
        except Exception:
            pass
    return None


@router.post("", response_model=ReminderResponse, status_code=status.HTTP_201_CREATED)
async def create_reminder(
    payload: ReminderCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    res = await reminder_service.create_reminder(db=db, user=current_user, payload=payload)
    try:
        rem = await reminder_service._get_owned(db, current_user.id, res.id)
        await notification_delivery_service.notify_remote_devices_sync(db, current_user.id, rem, "created")
    except Exception:
        pass
    return res


@router.get("", response_model=ReminderListResponse)
async def list_reminders(
    section: ReminderFilterSection = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.list_reminders(
        db=db, user_id=current_user.id, section=section, limit=limit, offset=offset
    )


@router.post("/parse", response_model=ReminderParseProposal)
async def parse_reminder_text(
    payload: ReminderParseRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    tz = payload.timezone or current_user.timezone or "Asia/Kolkata"
    morning_hhmm = payload.morning_default_hhmm
    if morning_hhmm is None:
        morning_hhmm = await _resolve_morning_default(db, current_user)
    return await reminder_parser_service.parse_reminder(
        text=payload.text,
        timezone_name=tz,
        reference_datetime=payload.reference_datetime,
        source="text",
        user_id=current_user.id,
        morning_default_hhmm=morning_hhmm,
    )


@router.post("/parse-audio", response_model=ReminderParseProposal)
async def parse_reminder_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    timezone_name: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    reference_datetime: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    max_bytes = VoiceService.MAX_FILE_BYTES
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio file exceeds the maximum allowed upload size.",
        )
    audio_bytes = await file.read(max_bytes + 1)
    effective_prompt = (prompt or "").strip() or QUICK_REMINDER_STT_PROMPT
    try:
        stt = await voice_service.process_voice(
            db=db,
            user=current_user,
            filename=file.filename or "reminder.wav",
            audio_bytes=audio_bytes,
            content_type=file.content_type,
            language=language,
            prompt=effective_prompt,
            action="transcribe_only",
            stt_model_override="whisper-large-v3",
        )
    except VoiceValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except GroqConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except GroqProviderError as exc:
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers)

    transcript = (stt.transcript or "").strip()
    if not transcript:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Could not detect speech in audio recording.",
        )

    parsed_ref_dt: Optional[datetime] = None
    if reference_datetime and reference_datetime.strip():
        try:
            parsed_ref_dt = datetime.fromisoformat(reference_datetime.strip().replace("Z", "+00:00"))
        except ValueError:
            parsed_ref_dt = None

    tz = (timezone_name or "").strip() or current_user.timezone or "Asia/Kolkata"
    morning_hhmm = await _resolve_morning_default(db, current_user)
    proposal = await reminder_parser_service.parse_reminder(
        text=transcript,
        timezone_name=tz,
        reference_datetime=parsed_ref_dt,
        source="voice",
        user_id=current_user.id,
        morning_default_hhmm=morning_hhmm,
        stt_detected_language=stt.detected_language,
    )
    proposal.transcript = transcript
    return proposal


@router.get("/{reminder_id}", response_model=ReminderResponse)
async def get_reminder(
    reminder_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.get_reminder(db=db, user_id=current_user.id, reminder_id=reminder_id)


@router.patch("/{reminder_id}", response_model=ReminderResponse)
async def update_reminder(
    reminder_id: str,
    payload: ReminderUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.update_reminder(
        db=db, user_id=current_user.id, reminder_id=reminder_id, payload=payload
    )


@router.post("/{reminder_id}/complete", response_model=ReminderResponse)
async def complete_reminder(
    reminder_id: str,
    payload: ReminderCompleteRequest = ReminderCompleteRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.complete_reminder(
        db=db, user_id=current_user.id, reminder_id=reminder_id, payload=payload
    )


@router.post("/{reminder_id}/snooze", response_model=ReminderResponse)
async def snooze_reminder(
    reminder_id: str,
    payload: ReminderSnoozeRequest = ReminderSnoozeRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.snooze_reminder(
        db=db, user_id=current_user.id, reminder_id=reminder_id, payload=payload
    )


@router.post("/{reminder_id}/dismiss", response_model=ReminderResponse)
async def dismiss_reminder(
    reminder_id: str,
    payload: ReminderDismissRequest = ReminderDismissRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.dismiss_reminder(
        db=db, user_id=current_user.id, reminder_id=reminder_id, payload=payload
    )


@router.delete("/{reminder_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_reminder(
    reminder_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await reminder_service.delete_reminder(db=db, user_id=current_user.id, reminder_id=reminder_id)


@router.post("/{reminder_id}/convert-to-task", response_model=ReminderConvertToTaskResponse)
async def convert_reminder_to_task(
    reminder_id: str,
    payload: ReminderConvertToTaskRequest = ReminderConvertToTaskRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await reminder_service.convert_to_task(
        db=db, user=current_user, reminder_id=reminder_id, payload=payload
    )


@router.put("/{reminder_id}/delivery", response_model=dict)
async def sync_reminder_delivery_state(
    reminder_id: str,
    payload: ReminderDeliverySyncRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rem = await reminder_service._get_owned(db, current_user.id, reminder_id)
    rows = await notification_delivery_service.sync_device_deliveries(
        db=db,
        user_id=current_user.id,
        reminder=rem,
        device_id=payload.device_id,
        entries=payload.entries,
    )
    return {"reminder_id": rem.id, "synced_count": len(rows)}
