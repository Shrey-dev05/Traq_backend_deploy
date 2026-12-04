import io
import math
import struct
from types import SimpleNamespace
import wave

import pytest
from httpx import AsyncClient

from app.ai.groq_service import GroqService
from app.ai.voice_service import VoiceService, VoiceValidationError
from app.core.config import settings


async def _get_auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _build_valid_wav_bytes(duration_seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(1200 * math.sin(2 * math.pi * 440 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_voice_validation_rejects_bad_format_empty_corrupt_oversized():
    svc = VoiceService()

    # Unsupported extension -> 415
    with pytest.raises(VoiceValidationError) as ext_err:
        svc.validate_audio_payload("malware.exe", b"1234", "application/octet-stream")
    assert ext_err.value.status_code == 415

    # Unsupported MIME -> 415
    with pytest.raises(VoiceValidationError) as mime_err:
        svc.validate_audio_payload("clip.wav", b"1234", "text/plain")
    assert mime_err.value.status_code == 415

    # Empty file -> 400
    with pytest.raises(VoiceValidationError) as empty_err:
        svc.validate_audio_payload("clip.wav", b"", "audio/wav")
    assert empty_err.value.status_code == 400

    # Corrupt WAV header -> 400
    with pytest.raises(VoiceValidationError) as corrupt_err:
        svc.validate_audio_payload("clip.wav", b"NOT_A_WAV_HEADER", "audio/wav")
    assert corrupt_err.value.status_code == 400

    # Oversized -> 413
    oversized = b"0" * (svc.MAX_FILE_BYTES + 1)
    with pytest.raises(VoiceValidationError) as size_err:
        svc.validate_audio_payload("big.mp3", oversized, "audio/mpeg")
    assert size_err.value.status_code == 413

    # Valid WAV -> returns clean duration
    wav = _build_valid_wav_bytes(duration_seconds=1.2)
    name, dur = svc.validate_audio_payload("voice.wav", wav, "audio/wav")
    assert name == "voice.wav"
    assert dur == 1.2


@pytest.mark.asyncio
async def test_voice_endpoint_requires_authentication(client: AsyncClient):
    wav = _build_valid_wav_bytes(0.5)
    resp = await client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("note.wav", wav, "audio/wav")},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_voice_endpoint_rejects_invalid_upload(client: AsyncClient):
    headers = await _get_auth_headers(client, "voice_invalid@example.com")
    resp = await client.post(
        "/api/v1/voice/transcribe",
        headers=headers,
        files={"file": ("script.py", b"print('hi')", "text/x-python")},
    )
    assert resp.status_code == 415


@pytest.mark.asyncio
async def test_live_groq_whisper_transcribe_real_wav(client: AsyncClient):
    headers = await _get_auth_headers(client, "voice_live_stt@example.com")
    wav_bytes = _build_valid_wav_bytes(duration_seconds=1.0)

    resp = await client.post(
        "/api/v1/voice/transcribe",
        headers=headers,
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"language": "en", "action": "transcribe_only"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["stt_model_used"] == settings.GROQ_STT_MODEL
    assert data["action"] == "transcribe_only"
    assert isinstance(data["transcript"], str)
    assert data["latency_ms"] > 0


@pytest.mark.asyncio
async def test_voice_to_understand_task_preserves_hinglish_and_english_wording(client: AsyncClient):
    from sqlalchemy import select
    from conftest import TestAsyncSessionLocal
    from app.models.user import User

    await _get_auth_headers(client, "voice_hinglish@example.com")

    class StubSTTService(GroqService):
        async def transcribe_audio(self, **kwargs):
            # Simulates Groq Whisper output preserving Hinglish wording
            return SimpleNamespace(
                text="Kal subah 10 baje DBMS assignment complete karna hai 90 minutes mein",
                language="hi",
                duration=3.4,
            )

    svc = VoiceService(service=StubSTTService(api_key="gsk_dummy"))
    wav_bytes = _build_valid_wav_bytes(1.0)

    async with TestAsyncSessionLocal() as db:
        res_u = await db.execute(select(User).where(User.email == "voice_hinglish@example.com"))
        user = res_u.scalar_one()

        result = await svc.process_voice(
            db=db,
            user=user,
            filename="hinglish.wav",
            audio_bytes=wav_bytes,
            content_type="audio/wav",
            action="understand_task",
        )
        assert result.stt_model_used == settings.GROQ_STT_MODEL
        assert result.detected_language == "hi"
        assert "DBMS assignment" in result.transcript
        assert result.task_understanding is not None
        assert "dbms" in result.task_understanding.task_name.lower()
        assert result.task_understanding.duration_minutes == 90
