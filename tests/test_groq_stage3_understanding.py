import pytest
from httpx import AsyncClient

from app.ai.groq_service import GroqProviderError
from app.ai.task_understanding import (
    build_strict_json_schema,
    parse_and_validate_json,
)
from app.core.config import settings
from app.schemas.ai import TaskBreakdownLLMOutput, TaskUnderstandLLMOutput


async def _get_auth_headers(client: AsyncClient, email: str = "stage3_user@example.com") -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_build_strict_json_schema_normalizes_nested_models():
    schema_wrapper = build_strict_json_schema(TaskBreakdownLLMOutput, "breakdown_test")
    assert schema_wrapper["type"] == "json_schema"
    assert schema_wrapper["json_schema"]["strict"] is True
    root = schema_wrapper["json_schema"]["schema"]
    assert root["additionalProperties"] is False
    assert set(root["required"]) == {"suggested_subtasks", "reasoning"}

    # Ensure nested $defs objects also enforce additionalProperties=False
    defs = root.get("$defs", {})
    assert len(defs) >= 1
    for def_obj in defs.values():
        if def_obj.get("type") == "object":
            assert def_obj["additionalProperties"] is False
            assert "title" in def_obj["properties"]
            assert set(def_obj["required"]) == set(def_obj["properties"].keys())


def test_parse_and_validate_json_rejects_invalid_and_contradictory_outputs():
    with pytest.raises(GroqProviderError) as empty_err:
        parse_and_validate_json("", TaskUnderstandLLMOutput)
    assert empty_err.value.status_code == 502

    with pytest.raises(GroqProviderError) as bad_json_err:
        parse_and_validate_json("{not valid json", TaskUnderstandLLMOutput)
    assert bad_json_err.value.status_code == 502

    # Out-of-bounds duration (-10) fails Pydantic validation cleanly
    with pytest.raises(GroqProviderError) as schema_err:
        parse_and_validate_json(
            '{"task_name": "Bad", "duration_minutes": -10}',
            TaskUnderstandLLMOutput,
        )
    assert schema_err.value.status_code == 502

    # Valid JSON wrapped in markdown fences is parsed cleanly
    valid = parse_and_validate_json(
        '```json\n{"task_name": "Write unit tests", "duration_minutes": 45}\n```',
        TaskUnderstandLLMOutput,
    )
    assert valid.task_name == "Write unit tests"
    assert valid.duration_minutes == 45


@pytest.mark.asyncio
async def test_stage3_endpoints_require_authentication(client: AsyncClient):
    endpoints = [
        ("/api/v1/ai/understand-input", {"text": "Write docs"}),
        ("/api/v1/ai/parse-routine", {"text": "Sleep at 11 PM, wake at 7 AM"}),
        ("/api/v1/ai/classify-task", {"title": "Study Linear Algebra"}),
        ("/api/v1/ai/breakdown-task", {"title": "Build compiler", "estimated_duration": 180}),
    ]
    for path, body in endpoints:
        resp = await client.post(path, json=body)
        assert resp.status_code == 401, f"Expected 401 for {path}"


@pytest.mark.asyncio
async def test_live_understand_task_with_duration_and_deadline(client: AsyncClient):
    headers = await _get_auth_headers(client, "understand_full@example.com")
    resp = await client.post(
        "/api/v1/ai/understand-input",
        headers=headers,
        json={
            "text": "I have to complete my Python assignment tomorrow. It will take around two hours and I want to finish it before evening.",
            "reference_datetime": "2026-12-01T10:00:00",
            "timezone": "UTC",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "python" in data["task_name"].lower()
    assert data["duration_minutes"] == 120
    assert data["deadline"] is not None
    assert data["deadline"].startswith("2026-12-02")
    assert data["category"] == "study"
    assert settings.GROQ_FAST_MODEL in data["model_used"]
    assert data["original_instruction"].startswith("I have to complete")


@pytest.mark.asyncio
async def test_live_understand_task_does_not_invent_missing_duration_or_deadline(client: AsyncClient):
    headers = await _get_auth_headers(client, "understand_missing@example.com")
    resp = await client.post(
        "/api/v1/ai/understand-input",
        headers=headers,
        json={
            "text": "Organize research notes",
            "reference_datetime": "2026-12-01T10:00:00",
            "timezone": "UTC",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["duration_minutes"] is None
    assert data["deadline"] is None
    assert data["requires_confirmation"] is True
    assert "duration_minutes" in data["unknown_fields"]
    assert "deadline" in data["unknown_fields"]
    assert len(data["clarification_questions"]) >= 1


@pytest.mark.asyncio
async def test_live_parse_routine_with_groq(client: AsyncClient):
    headers = await _get_auth_headers(client, "parse_routine_ai@example.com")
    resp = await client.post(
        "/api/v1/ai/parse-routine",
        headers=headers,
        json={
            "text": "I wake up at 7:00 AM, work from 9:00 AM to 5:00 PM Monday through Friday, go to the gym at 6:00 PM for 1 hour on Mon/Wed/Fri, and sleep by 11:00 PM.",
            "timezone": "UTC",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert settings.GROQ_FAST_MODEL in data["model_used"]
    assert data["requires_user_confirmation"] is True
    assert len(data["extracted_items"]) >= 3


@pytest.mark.asyncio
async def test_live_classify_and_breakdown_task_with_cross_user_check(client: AsyncClient):
    headers_a = await _get_auth_headers(client, "classify_a@example.com")
    headers_b = await _get_auth_headers(client, "classify_b@example.com")

    # 1. Live classify task
    cls_resp = await client.post(
        "/api/v1/ai/classify-task",
        headers=headers_a,
        json={
            "title": "Design distributed consensus protocol & write formal proofs",
            "estimated_duration": 180,
        },
    )
    assert cls_resp.status_code == 200, cls_resp.text
    cls_data = cls_resp.json()
    assert cls_data["cognitive_load"] == "deep_work"
    assert cls_data["difficulty"] in {"hard", "expert", "moderate"}
    assert settings.GROQ_FAST_MODEL in cls_data["model_used"]

    # 2. User A creates a real task, requests AI breakdown via primary model (120B)
    task_resp = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "Migrate PostgreSQL schema and benchmark queries", "estimated_duration": 180},
    )
    task_id = task_resp.json()["id"]

    bd_resp = await client.post(
        "/api/v1/ai/breakdown-task",
        headers=headers_a,
        json={"task_id": task_id},
    )
    assert bd_resp.status_code == 200, bd_resp.text
    bd_data = bd_resp.json()
    assert bd_data["parent_task_id"] == task_id
    assert bd_data["total_duration_minutes"] == 180
    assert bd_data["requires_user_approval"] is True
    assert len(bd_data["suggested_subtasks"]) >= 2
    assert settings.GROQ_PRIMARY_MODEL in bd_data["model_used"]

    # 3. User B cannot access User A's task_id for breakdown
    bd_b = await client.post(
        "/api/v1/ai/breakdown-task",
        headers=headers_b,
        json={"task_id": task_id},
    )
    assert bd_b.status_code == 404
