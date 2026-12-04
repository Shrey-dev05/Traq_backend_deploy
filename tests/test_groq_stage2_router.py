import pytest
from httpx import AsyncClient

from app.ai.groq_service import GroqProviderError, GroqService
from app.ai.model_router import (
    AIOperation,
    ModelRouter,
    get_model_capabilities,
)
from app.core.config import settings


async def _get_auth_headers(client: AsyncClient, email: str = "router_stage2@example.com") -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_operation_routing_matches_roadmap():
    router = ModelRouter()

    # Lightweight operations -> fast model (GPT-OSS-20B)
    simple = router.resolve(AIOperation.SIMPLE_TASK_EXTRACTION)
    assert simple.tier == "fast"
    assert simple.model == settings.GROQ_FAST_MODEL
    assert simple.reasoning_effort == "low"
    assert simple.critical is False

    routine = router.resolve(AIOperation.ROUTINE_PARSING)
    assert routine.tier == "fast"
    assert routine.model == settings.GROQ_FAST_MODEL
    assert routine.reasoning_effort == "medium"

    cat = router.resolve(AIOperation.BASIC_CATEGORIZATION)
    assert cat.tier == "fast"
    assert cat.reasoning_effort == "low"

    diff = router.resolve(AIOperation.DIFFICULTY_CLASSIFICATION)
    assert diff.tier == "fast"
    assert diff.reasoning_effort == "low"

    # Complex operations -> primary model (GPT-OSS-120B)
    breakdown = router.resolve(AIOperation.COMPLEX_TASK_BREAKDOWN)
    assert breakdown.tier == "primary"
    assert breakdown.model == settings.GROQ_PRIMARY_MODEL
    assert breakdown.reasoning_effort == "medium"
    assert breakdown.critical is True
    assert breakdown.allow_fallback is False

    interruption = router.resolve(AIOperation.URGENT_INTERRUPTION)
    assert interruption.tier == "primary"
    assert interruption.model == settings.GROQ_PRIMARY_MODEL
    assert interruption.reasoning_effort == "high"
    assert interruption.critical is True
    assert interruption.allow_fallback is False

    conflict = router.resolve(AIOperation.CONFLICT_ANALYSIS)
    assert conflict.tier == "primary"
    assert conflict.model == settings.GROQ_PRIMARY_MODEL
    assert conflict.reasoning_effort == "high"
    assert conflict.critical is True
    assert conflict.allow_fallback is False

    stt = router.resolve(AIOperation.VOICE_TRANSCRIPTION)
    assert stt.tier == "stt"
    assert stt.model == settings.GROQ_STT_MODEL
    assert stt.capabilities.is_stt_model is True


def test_model_selection_is_configurable_without_source_edits():
    custom_svc = GroqService(
        api_key="gsk_dummy_key_for_unit_test",
        primary_model="openai/gpt-oss-120b",
        fast_model="llama-3.3-70b-versatile",
        stt_model="whisper-large-v3-turbo",
    )
    router = ModelRouter(service=custom_svc)

    fast_decision = router.resolve(AIOperation.SIMPLE_TASK_EXTRACTION)
    assert fast_decision.model == "llama-3.3-70b-versatile"
    # Llama does not support reasoning_effort, so router strips it automatically
    assert fast_decision.reasoning_effort is None

    primary_decision = router.resolve(AIOperation.URGENT_INTERRUPTION)
    assert primary_decision.model == "openai/gpt-oss-120b"
    assert primary_decision.reasoning_effort == "high"


def test_unsupported_parameters_are_stripped():
    router = ModelRouter()

    # 1. GPT-OSS supports reasoning_effort & include_reasoning & json_schema,
    #    but NOT reasoning_format or parallel_tool_calls
    oss_filtered = router.filter_chat_params(
        "openai/gpt-oss-120b",
        {
            "temperature": 0.1,
            "reasoning_effort": "high",
            "reasoning_format": "parsed",
            "include_reasoning": False,
            "parallel_tool_calls": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
        },
    )
    assert oss_filtered["reasoning_effort"] == "high"
    assert oss_filtered["include_reasoning"] is False
    assert "reasoning_format" not in oss_filtered
    assert "parallel_tool_calls" not in oss_filtered
    assert oss_filtered["response_format"]["type"] == "json_schema"

    # 2. Llama-3.3 does NOT support reasoning_effort or json_schema
    llama_filtered = router.filter_chat_params(
        "llama-3.3-70b-versatile",
        {
            "temperature": 0.1,
            "reasoning_effort": "high",
            "include_reasoning": True,
            "reasoning_format": "hidden",
            "parallel_tool_calls": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
        },
    )
    assert "reasoning_effort" not in llama_filtered
    assert "include_reasoning" not in llama_filtered
    assert "reasoning_format" not in llama_filtered
    assert "parallel_tool_calls" not in llama_filtered
    assert llama_filtered["response_format"] == {"type": "json_object"}

    # 3. Unknown custom model preserves only safe standard parameters
    unknown_caps = get_model_capabilities("custom/unlisted-model-v1")
    assert unknown_caps.supports_reasoning_effort is False
    unknown_filtered = router.filter_chat_params(
        "custom/unlisted-model-v1",
        {"reasoning_effort": "low", "temperature": 0.2},
    )
    assert "reasoning_effort" not in unknown_filtered
    assert unknown_filtered["temperature"] == 0.2


@pytest.mark.asyncio
async def test_critical_operation_never_silently_downgrades_on_failure():
    calls = []

    class FailingPrimaryService(GroqService):
        async def chat_completion(self, messages, model=None, **kwargs):
            calls.append(model)
            raise GroqProviderError(status_code=503, message="Primary model temporarily unavailable")

    router = ModelRouter(service=FailingPrimaryService(api_key="gsk_dummy_test_key"))

    with pytest.raises(GroqProviderError) as exc_info:
        await router.execute_chat(
            operation=AIOperation.URGENT_INTERRUPTION,
            messages=[{"role": "user", "content": "Urgent client outage right now"}],
        )

    assert exc_info.value.status_code == 503
    assert calls == [settings.GROQ_PRIMARY_MODEL]


@pytest.mark.asyncio
async def test_routing_table_endpoint_auth_and_contents(client: AsyncClient):
    unauth = await client.get("/api/v1/ai/routing-table")
    assert unauth.status_code == 401

    headers = await _get_auth_headers(client)
    resp = await client.get("/api/v1/ai/routing-table", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "groq"
    by_op = {rule["operation"]: rule for rule in data["rules"]}
    assert by_op["simple_task_extraction"]["model"] == settings.GROQ_FAST_MODEL
    assert by_op["simple_task_extraction"]["reasoning_effort"] == "low"
    assert by_op["routine_parsing"]["reasoning_effort"] == "medium"
    assert by_op["urgent_interruption"]["model"] == settings.GROQ_PRIMARY_MODEL
    assert by_op["urgent_interruption"]["reasoning_effort"] == "high"
    assert by_op["urgent_interruption"]["critical"] is True
    assert "gsk_" not in resp.text


@pytest.mark.asyncio
async def test_live_routed_execution_fast_and_primary():
    router = ModelRouter()

    fast_res = await router.execute_chat(
        operation=AIOperation.SIMPLE_TASK_EXTRACTION,
        messages=[{"role": "user", "content": "Reply with the word ROUTED_FAST"}],
        max_completion_tokens=128,
    )
    assert settings.GROQ_FAST_MODEL in fast_res.executed_model
    assert fast_res.reasoning_effort_applied == "low"
    assert fast_res.fallback_used is False
    assert len(fast_res.content) > 0

    primary_res = await router.execute_chat(
        operation=AIOperation.URGENT_INTERRUPTION,
        messages=[{"role": "user", "content": "Reply with the word ROUTED_PRIMARY"}],
        max_completion_tokens=256,
    )
    assert settings.GROQ_PRIMARY_MODEL in primary_res.executed_model
    assert primary_res.reasoning_effort_applied == "high"
    assert primary_res.fallback_used is False
    assert len(primary_res.content) > 0
