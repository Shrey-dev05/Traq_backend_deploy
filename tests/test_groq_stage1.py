from pathlib import Path
import pytest
from httpx import AsyncClient

from app.ai.groq_service import (
    GroqConfigurationError,
    GroqProviderError,
    GroqService,
    groq_service,
    sanitize_sensitive_text,
)
from app.core.config import settings


async def _get_auth_headers(client: AsyncClient, email: str = "groq_stage1@example.com") -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_secret_not_exposed_in_settings_repr():
    rendered = f"{repr(settings)} {str(settings)}"
    assert "gsk_" not in rendered
    if settings.GROQ_API_KEY:
        assert settings.GROQ_API_KEY not in rendered


def test_sanitize_sensitive_text_redacts_keys_and_bearer():
    raw = "Error using Bearer secret-jwt-token and key gsk_abc123XYZ_999 in header"
    cleaned = sanitize_sensitive_text(raw)
    assert "gsk_abc123XYZ_999" not in cleaned
    assert "secret-jwt-token" not in cleaned
    assert "[REDACTED_GROQ_KEY]" in cleaned
    assert "Bearer [REDACTED]" in cleaned


def test_mobile_bundle_contains_no_groq_secrets_or_direct_calls():
    mobile_src = Path(__file__).resolve().parents[2] / "mobile" / "src"
    assert mobile_src.exists()
    for path in mobile_src.rglob("*"):
        if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".jsx", ".json"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert "GROQ_API_KEY" not in content, f"GROQ_API_KEY leaked in {path}"
            assert "api.groq.com" not in content, f"Direct Groq URL found in {path}"
            assert "gsk_" not in content, f"Groq API key prefix found in {path}"


@pytest.mark.asyncio
async def test_ai_endpoints_require_authentication(client: AsyncClient):
    r_status = await client.get("/api/v1/ai/status")
    assert r_status.status_code == 401

    r_conn = await client.post("/api/v1/ai/test-connection", json={"target": "fast"})
    assert r_conn.status_code == 401


@pytest.mark.asyncio
async def test_ai_status_endpoint_hides_secrets(client: AsyncClient):
    headers = await _get_auth_headers(client, "ai_status@example.com")
    resp = await client.get("/api/v1/ai/status", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "groq"
    assert data["configured"] is True
    assert data["primary_model"] == settings.GROQ_PRIMARY_MODEL
    assert data["fast_model"] == settings.GROQ_FAST_MODEL
    assert data["stt_model"] == settings.GROQ_STT_MODEL
    assert "gsk_" not in resp.text
    assert "api_key" not in resp.text.lower()


@pytest.mark.asyncio
async def test_missing_or_placeholder_key_returns_sanitized_503(client: AsyncClient, monkeypatch):
    headers = await _get_auth_headers(client, "missing_key@example.com")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")

    svc = GroqService(api_key="")
    assert svc.is_configured() is False
    with pytest.raises(GroqConfigurationError):
        await svc.test_connection(target="fast")

    resp = await client.post("/api/v1/ai/test-connection", json={"target": "fast"}, headers=headers)
    assert resp.status_code == 503
    assert "not configured" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_invalid_key_produces_sanitized_error():
    fake_bad_key = "gsk_invalid_test_key_000000000000"
    svc = GroqService(api_key=fake_bad_key, timeout_seconds=10.0)
    with pytest.raises(GroqProviderError) as exc_info:
        await svc.test_connection(target="fast")
    assert exc_info.value.status_code == 502
    assert fake_bad_key not in exc_info.value.message
    assert "gsk_" not in exc_info.value.message


@pytest.mark.asyncio
async def test_live_groq_connection_fast_model(client: AsyncClient):
    assert groq_service.is_configured(), "GROQ_API_KEY must be configured in backend/.env"
    headers = await _get_auth_headers(client, "live_fast@example.com")
    resp = await client.post(
        "/api/v1/ai/test-connection",
        json={"target": "fast"},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["connected"] is True
    assert data["provider"] == "groq"
    assert data["target"] == "fast"
    assert settings.GROQ_FAST_MODEL in data["model"]
    assert len(data["reply"]) > 0
    assert data["latency_ms"] > 0
    assert data["usage"].get("total_tokens", 0) > 0


@pytest.mark.asyncio
async def test_live_groq_connection_primary_model(client: AsyncClient):
    assert groq_service.is_configured(), "GROQ_API_KEY must be configured in backend/.env"
    headers = await _get_auth_headers(client, "live_primary@example.com")
    resp = await client.post(
        "/api/v1/ai/test-connection",
        json={"target": "primary"},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["connected"] is True
    assert data["provider"] == "groq"
    assert data["target"] == "primary"
    assert settings.GROQ_PRIMARY_MODEL in data["model"]
    assert len(data["reply"]) > 0
    assert data["latency_ms"] > 0
    assert data["usage"].get("total_tokens", 0) > 0
