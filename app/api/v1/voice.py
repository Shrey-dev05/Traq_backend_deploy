from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.groq_service import GroqConfigurationError, GroqProviderError
from app.ai.voice_service import VoiceActionMode, VoiceService, VoiceValidationError, voice_service
from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.schemas.ai import VoiceTranscribeResponse

router = APIRouter()


@router.post(
    "/transcribe",
    response_model=VoiceTranscribeResponse,
    summary="Transcribe uploaded audio via Groq Whisper and optionally route to AI extraction or agent",
)
async def transcribe_voice_input(
    file: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    action: VoiceActionMode = Form(default="transcribe_only"),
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
    try:
        return await voice_service.process_voice(
            db=db,
            user=current_user,
            filename=file.filename or "recording.wav",
            audio_bytes=audio_bytes,
            content_type=file.content_type,
            language=language,
            prompt=prompt,
            action=action,
        )
    except VoiceValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        )
    except GroqConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except GroqProviderError as exc:
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers=headers,
        )
