import io
from pathlib import Path
import re
import time
from typing import Literal, Optional, Tuple
import wave

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agent_orchestrator import agent_orchestrator
from app.ai.groq_service import GroqService, groq_service
from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.task_understanding import task_understanding_service
from app.core.logging import logger
from app.models.user import User
from app.schemas.ai import (
    AgentChatResponse,
    VoiceTranscribeResponse,
)
from app.scheduling.rescheduler import ai_rescheduler_service

VoiceActionMode = Literal["transcribe_only", "understand_task", "handle_interruption", "agent"]

# Pure bilingual sample utterances (not meta-instructions) so Whisper naturally
# conditions toward crisp digits, AM/PM, and readable Hinglish + English reminder phrasing.
QUICK_REMINDER_STT_PROMPT = (
    "Mujhe kal subah 8 baje mummy ko dawai dene ka yaad dilana. "
    "Aaj shaam saade 6 baje Rahul ko call karna hai. "
    "7 December ko dopahar 3 baje apna assignment submit karna hai. "
    "Parso 20 minute baad meeting hai. "
    "Har roz raat 9 baje paani peena hai. "
    "Remind me to pay electricity bill tomorrow at 9 AM."
)

_WHISPER_HALLUCINATION_RE = re.compile(
    r"^\s*(?:thanks?\s+for\s+watching[.!]?|thank\s+you\.?|subscribe\s+to\s+(?:my|our)\s+channel[.!]?|subtitles\s+by\b.*|you|you\.)\s*$",
    flags=re.IGNORECASE,
)

SUPPORTED_AUDIO_EXTENSIONS = {
    ".flac",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}

SUPPORTED_MIME_TYPES = {
    "audio/flac",
    "audio/mp3",
    "audio/mpeg",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
    "audio/ogg",
    "audio/opus",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/webm",
    "video/mp4",
    "video/webm",
    "application/octet-stream",
}


class VoiceValidationError(Exception):
    """Raised when uploaded audio violates format, size, or duration constraints."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class VoiceService:
    """
    Stage 6 Speech-to-Action Voice Intelligence Service.
    - Validates uploaded audio format, size, and WAV duration.
    - Transcribes in-memory via Groq Whisper (without retaining raw audio).
    - Preserves original wording across English, Hindi, and Hinglish.
    - Routes transcript through validated task-understanding, interruption, or agent pipelines.
    """

    MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB Groq limit
    MAX_DURATION_SECONDS = 600.0  # 10 minutes max per voice command

    def __init__(
        self,
        service: Optional[GroqService] = None,
        router: Optional[ModelRouter] = None,
    ):
        self._service = service or groq_service
        self._router = router or model_router

    def validate_audio_payload(
        self,
        filename: str,
        audio_bytes: bytes,
        content_type: Optional[str] = None,
    ) -> Tuple[str, Optional[float]]:
        clean_name = (filename or "recording.wav").strip()
        ext = Path(clean_name).suffix.lower()

        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise VoiceValidationError(
                status_code=415,
                message=f"Unsupported audio format '{ext or 'unknown'}'. Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
            )

        if content_type:
            base_ct = content_type.split(";")[0].strip().lower()
            if base_ct and base_ct not in SUPPORTED_MIME_TYPES:
                raise VoiceValidationError(
                    status_code=415,
                    message=f"Unsupported audio MIME type '{base_ct}'.",
                )

        if not audio_bytes:
            raise VoiceValidationError(
                status_code=400,
                message="Uploaded audio file is empty.",
            )

        if len(audio_bytes) > self.MAX_FILE_BYTES:
            raise VoiceValidationError(
                status_code=413,
                message="Uploaded audio exceeds the 25 MB maximum size limit.",
            )

        duration_sec: Optional[float] = None
        if ext == ".wav":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate <= 0 or frames <= 0:
                        raise VoiceValidationError(
                            status_code=400,
                            message="WAV audio contains no valid audio frames.",
                        )
                    duration_sec = round(frames / float(rate), 2)
            except VoiceValidationError:
                raise
            except Exception:
                raise VoiceValidationError(
                    status_code=400,
                    message="Uploaded WAV file header is invalid or corrupted.",
                )

            if duration_sec > self.MAX_DURATION_SECONDS:
                raise VoiceValidationError(
                    status_code=400,
                    message=f"Audio duration ({duration_sec}s) exceeds maximum allowed {int(self.MAX_DURATION_SECONDS)}s.",
                )

        return clean_name, duration_sec

    async def process_voice(
        self,
        db: AsyncSession,
        user: User,
        filename: str,
        audio_bytes: bytes,
        content_type: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        action: VoiceActionMode = "transcribe_only",
        stt_model_override: Optional[str] = None,
    ) -> VoiceTranscribeResponse:
        clean_name, wav_duration = self.validate_audio_payload(
            filename=filename,
            audio_bytes=audio_bytes,
            content_type=content_type,
        )

        decision = self._router.resolve(AIOperation.VOICE_TRANSCRIPTION)
        chosen_stt_model = (stt_model_override or "").strip() or decision.model
        started = time.perf_counter()

        try:
            raw_stt = await self._service.transcribe_audio(
                audio_bytes=audio_bytes,
                filename=clean_name,
                content_type=content_type,
                model=chosen_stt_model,
                language=language.strip() if language else None,
                prompt=prompt.strip() if prompt else None,
                user_id=user.id,
            )
        except Exception as exc:
            if stt_model_override and chosen_stt_model != decision.model:
                logger.warning(
                    "STT override model '%s' failed (%s); falling back to '%s'.",
                    chosen_stt_model,
                    exc,
                    decision.model,
                )
                chosen_stt_model = decision.model
                raw_stt = await self._service.transcribe_audio(
                    audio_bytes=audio_bytes,
                    filename=clean_name,
                    content_type=content_type,
                    model=decision.model,
                    language=language.strip() if language else None,
                    prompt=prompt.strip() if prompt else None,
                    user_id=user.id,
                )
            else:
                raise
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        # Immediately release raw audio buffer reference (privacy / zero retention)
        del audio_bytes

        transcript = (getattr(raw_stt, "text", None) or "").strip()
        if transcript and _WHISPER_HALLUCINATION_RE.match(transcript):
            logger.info("Filtered probable Whisper silence hallucination artifact.")
            transcript = ""
        detected_language = getattr(raw_stt, "language", None)
        stt_duration = getattr(raw_stt, "duration", None)
        final_duration = (
            round(float(stt_duration), 2) if stt_duration is not None else wav_duration
        )

        logger.info(
            "Voice transcription completed (model=%s, lang=%s, chars=%d, action=%s, latency_ms=%s)",
            chosen_stt_model,
            detected_language or "auto",
            len(transcript),
            action,
            latency_ms,
        )

        english_transcript: Optional[str] = None
        if (
            transcript
            and action != "transcribe_only"
            and task_understanding_service.needs_hinglish_translation(transcript, detected_language)
        ):
            english_transcript = await task_understanding_service.translate_hinglish_to_english(
                transcript, user_id=user.id
            )
        effective_text = english_transcript or transcript

        task_understanding = None
        interruption_proposal = None
        agent_result = None

        if effective_text:
            if action == "understand_task":
                task_understanding = await task_understanding_service.understand_task(
                    text=effective_text,
                    timezone_name=user.timezone or "UTC",
                    user_id=user.id,
                )
            elif action == "handle_interruption":
                interruption_proposal = await ai_rescheduler_service.handle_interruption(
                    db=db,
                    user=user,
                    text=effective_text,
                )
            elif action == "agent":
                res = await agent_orchestrator.run(
                    db=db,
                    user=user,
                    instruction=effective_text,
                    max_iterations=5,
                    allow_write=True,
                )
                agent_result = AgentChatResponse(**res)

        return VoiceTranscribeResponse(
            transcript=transcript,
            english_transcript=english_transcript,
            detected_language=detected_language,
            duration_seconds=final_duration,
            stt_model_used=chosen_stt_model,
            action=action,
            latency_ms=latency_ms,
            task_understanding=task_understanding,
            interruption_proposal=interruption_proposal,
            agent_result=agent_result,
        )


voice_service = VoiceService()
