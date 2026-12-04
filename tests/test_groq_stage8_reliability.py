from datetime import date, datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from groq import (
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)
from httpx import AsyncClient
from sqlalchemy import select

import app.ai.groq_service as groq_service_mod
from app.ai.agent_orchestrator import agent_orchestrator
from app.ai.groq_service import GroqProviderError, GroqService, groq_service
from app.ai.model_router import (
    AIOperation,
    ModelRouter,
    OperationPolicy,
    RoutedChatResult,
)
from app.ai.reliability import AIQuotaTracker, RetryConfig, ai_quota_tracker, compute_backoff_delay
from app.ai.task_understanding import parse_and_validate_json
from app.ai.tool_registry import ToolPermissionError, tool_registry
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task
from app.models.user import User
from app.scheduling.constraints import FreeSlot, HardConstraintConfig, SchedulingTaskSpec
from app.scheduling.optimizer import ortools_optimizer
from app.schemas.ai import TaskUnderstandLLMOutput
from app.services.schedule_validator import schedule_validator
from conftest import TestAsyncSessionLocal


_GROQ_MOD = sys.modules["app.ai.groq_service"]


@pytest.fixture(autouse=True)
def _reset_global_quota_tracker():
    ai_quota_tracker.reset()
    yield
    ai_quota_tracker.reset()


def _make_fake_httpx_response(status_code: int, headers: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, headers=headers or {}, request=req)


def _make_chat_response(content: str, model: str = "openai/gpt-oss-20b", total_tokens: int = 42):
    msg = SimpleNamespace(content=content, tool_calls=[])
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=20, completion_tokens=total_tokens - 20, total_tokens=total_tokens)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


async def _get_auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Stage 8 Core Reliability Mechanics
# ---------------------------------------------------------------------------


def test_backoff_respects_retry_after_and_caps_jitter():
    cfg = RetryConfig(max_retries=3, base_delay_seconds=0.5, max_delay_seconds=4.0)
    assert compute_backoff_delay(0, cfg, retry_after_header="2.5") == pytest.approx(2.5)
    assert compute_backoff_delay(1, cfg, retry_after_header="30") == pytest.approx(4.0)

    delays = [compute_backoff_delay(2, cfg, retry_after_header=None) for _ in range(25)]
    for d in delays:
        assert 0.5 <= d <= 4.0


@pytest.mark.asyncio
async def test_bounded_retry_with_429_retry_after_and_success():
    tracker = AIQuotaTracker(user_daily_request_limit=50, org_daily_token_limit=10000)
    svc = GroqService(
        api_key="gsk_test_mock_key_value_not_real",
        retry_config=RetryConfig(max_retries=2, base_delay_seconds=0.25, max_delay_seconds=2.0),
        quota_tracker=tracker,
    )

    resp_429 = _make_fake_httpx_response(429, headers={"retry-after": "1.5"})
    rate_err = RateLimitError("Rate limit exceeded", response=resp_429, body=None)
    calls = {"count": 0}

    class FakeCompletions:
        async def create(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise rate_err
            return _make_chat_response('{"ok": true}', total_tokens=100)

    class FakeClient:
        def __init__(self, **kwargs):
            self.timeout = kwargs["timeout"]
            self.max_retries = kwargs["max_retries"]
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    sleep_calls = []

    async def fake_sleep(delay):
        sleep_calls.append(delay)

    with patch.object(_GROQ_MOD, "AsyncGroq", FakeClient), patch.object(
        _GROQ_MOD.asyncio, "sleep", side_effect=fake_sleep
    ):
        res = await svc.chat_completion(
            messages=[{"role": "user", "content": "hello"}],
            timeout=12.0,
            user_id="user-retry",
        )

    assert calls["count"] == 2
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == pytest.approx(1.5)
    assert res.usage.total_tokens == 100
    summary = tracker.get_usage_summary("user-retry")
    assert summary["user_requests_used"] == 1
    assert summary["org_tokens_used"] == 100


@pytest.mark.asyncio
async def test_non_retryable_401_403_400_fail_immediately_without_retries():
    tracker = AIQuotaTracker(user_daily_request_limit=50, org_daily_token_limit=10000)
    svc = GroqService(
        api_key="gsk_test_mock_key_value_not_real",
        retry_config=RetryConfig(max_retries=3, base_delay_seconds=0.5, max_delay_seconds=4.0),
        quota_tracker=tracker,
    )

    exceptions_to_test = [
        (AuthenticationError("Bad key gsk_real_secret_abc", response=_make_fake_httpx_response(401), body=None), 502),
        (PermissionDeniedError("Model blocked", response=_make_fake_httpx_response(403), body=None), 502),
        (BadRequestError("Invalid schema gsk_real_secret_xyz", response=_make_fake_httpx_response(400), body=None), 400),
    ]

    for sdk_exc, expected_http in exceptions_to_test:
        calls = {"count": 0}

        class FakeCompletions:
            async def create(self, **kwargs):
                calls["count"] += 1
                raise sdk_exc

        class FakeClient:
            def __init__(self, **kwargs):
                assert kwargs["max_retries"] == 0
                self.chat = SimpleNamespace(completions=FakeCompletions())

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        with patch.object(_GROQ_MOD, "AsyncGroq", FakeClient), patch.object(
            _GROQ_MOD.asyncio, "sleep", new_callable=AsyncMock
        ) as mock_sleep:
            with pytest.raises(GroqProviderError) as exc_info:
                await svc.chat_completion(
                    messages=[{"role": "user", "content": "hi"}],
                    user_id="user-non-retry",
                )

        assert exc_info.value.status_code == expected_http
        assert "gsk_" not in exc_info.value.message
        assert calls["count"] == 1
        mock_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_per_user_and_org_quotas_and_usage_endpoint(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_quota@example.com")

    usage_resp = await client.get("/api/v1/ai/usage", headers=headers)
    assert usage_resp.status_code == 200
    body = usage_resp.json()
    assert body["user_requests_used"] == 0
    assert body["org_tokens_used"] == 0

    tracker = AIQuotaTracker(user_daily_request_limit=2, org_daily_token_limit=50000)
    svc = GroqService(
        api_key="gsk_test_mock_key_value_not_real",
        retry_config=RetryConfig(max_retries=0),
        quota_tracker=tracker,
    )

    class FakeCompletions:
        async def create(self, **kwargs):
            return _make_chat_response('{"ok": true}', total_tokens=50)

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    with patch.object(_GROQ_MOD, "AsyncGroq", FakeClient):
        await svc.chat_completion(messages=[{"role": "user", "content": "1"}], user_id="u1")
        await svc.chat_completion(messages=[{"role": "user", "content": "2"}], user_id="u1")
        with pytest.raises(GroqProviderError) as limit_exc:
            await svc.chat_completion(messages=[{"role": "user", "content": "3"}], user_id="u1")
        assert limit_exc.value.status_code == 429
        assert limit_exc.value.error_code == "quota_exceeded"
        assert limit_exc.value.retry_after is not None

        res_u2 = await svc.chat_completion(messages=[{"role": "user", "content": "4"}], user_id="u2")
        assert res_u2.usage.total_tokens == 50

    org_tracker = AIQuotaTracker(user_daily_request_limit=100, org_daily_token_limit=80)
    org_tracker.record_success("other-user", total_tokens=80)
    with pytest.raises(Exception):
        org_tracker.check_quota("fresh-user")


# ---------------------------------------------------------------------------
# Stage 8 Roadmap Test Scenarios 1 - 15
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario_1_2_3_understand_breakdown_and_urgent_interruption(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_s123@example.com")

    s1_json = (
        '{"task_name":"Prepare tax receipts","description":"Collect PDF receipts",'
        '"duration_minutes":45,"deadline":"2026-12-03T18:00:00Z","priority":"high",'
        '"cognitive_load":"medium","category":"chore","preferred_window":"morning",'
        '"flexibility":"flexible","splittable":false,"minimum_session_minutes":30,'
        '"requires_confirmation":false,"unknown_fields":[],"clarification_questions":[]}'
    )
    s2_json = (
        '{"suggested_subtasks":['
        '{"title":"Draft checklist","duration_minutes":60,"cognitive_load":"medium","preferred_window":"morning","prerequisite_index":null},'
        '{"title":"Run smoke suite","duration_minutes":120,"cognitive_load":"deep_work","preferred_window":"morning","prerequisite_index":0}'
        '],"reasoning":"Sequential build and verify"}'
    )
    s3_json = (
        '{"title":"Production hotfix call","duration_minutes":45,'
        '"start_time_hhmm":"14:00","deadline_hhmm":"16:00",'
        '"is_fixed_appointment":true,"priority":"P1",'
        '"urgency_reason":"Critical production outage response",'
        '"requires_clarification":false,"clarification_question":null}'
    )

    with patch.object(
        groq_service,
        "chat_completion",
        side_effect=[
            _make_chat_response(s1_json, model="openai/gpt-oss-20b"),
            _make_chat_response(s2_json, model="openai/gpt-oss-120b"),
            _make_chat_response(s3_json, model="openai/gpt-oss-120b"),
        ],
    ):
        r1 = await client.post(
            "/api/v1/ai/understand-input",
            json={"text": "Prepare tax receipts for 45 mins by Thursday evening"},
            headers=headers,
        )
        assert r1.status_code == 200
        assert r1.json()["task_name"] == "Prepare tax receipts"
        assert r1.json()["duration_minutes"] == 45

        r2 = await client.post(
            "/api/v1/ai/breakdown-task",
            json={"title": "Launch beta", "estimated_duration": 180},
            headers=headers,
        )
        assert r2.status_code == 200
        assert len(r2.json()["suggested_subtasks"]) == 2

        r3 = await client.post(
            "/api/v1/ai/handle-interruption",
            json={"text": "Urgent production hotfix call at 2pm for 45 minutes", "target_date": "2026-12-02"},
            headers=headers,
        )
        assert r3.status_code == 200
        assert r3.json()["interpretation"]["title"] == "Production hotfix call"
        assert r3.json()["proposal"]["diff"]["is_feasible"] is True


@pytest.mark.asyncio
async def test_scenario_4_partial_completion_and_memory(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_s4@example.com")
    create_resp = await client.post(
        "/api/v1/tasks",
        json={
            "title": "Write whitepaper",
            "category": "study",
            "priority": "P2",
            "cognitive_load": "deep_work",
            "estimated_duration": 120,
            "splittable": True,
            "min_session_duration": 30,
        },
        headers=headers,
    )
    assert create_resp.status_code == 201
    task_id = create_resp.json()["id"]

    partial = await client.post(
        f"/api/v1/tasks/{task_id}/progress",
        json={
            "completion_state": "PARTIALLY_COMPLETED",
            "actual_duration_minutes": 45,
            "remaining_duration_minutes": 75,
            "session_notes": "Drafted intro",
        },
        headers=headers,
    )
    assert partial.status_code == 200
    assert partial.json()["status"] == "partially_completed"
    assert partial.json()["remaining_effort"] == 75


def test_scenario_5_and_6_daily_overflow_and_sunday_recovery_policy():
    monday = date(2026, 12, 7)  # Monday
    sunday = date(2026, 12, 13)  # Sunday

    monday_slot = FreeSlot(
        slot_index=0,
        target_date=monday,
        start_at=datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc),
        duration_minutes=60,
        is_sunday=False,
        time_of_day="morning",
    )
    sunday_slot = FreeSlot(
        slot_index=1,
        target_date=sunday,
        start_at=datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc),
        duration_minutes=120,
        is_sunday=True,
        time_of_day="morning",
    )

    regular_1 = SchedulingTaskSpec(
        task_id="t1",
        title="Task 1",
        duration_minutes=60,
        priority="P1",
        cognitive_load="deep_work",
        preferred_window="morning",
        splittable=False,
        min_session_duration=30,
        is_sunday_eligible=False,
    )
    regular_overflow = SchedulingTaskSpec(
        task_id="t2",
        title="Overflow Task",
        duration_minutes=60,
        priority="P2",
        cognitive_load="medium",
        preferred_window="morning",
        splittable=False,
        min_session_duration=30,
        is_sunday_eligible=False,
    )
    carryover = SchedulingTaskSpec(
        task_id="t3",
        title="Unfinished Weekly Carryover",
        duration_minutes=60,
        priority="P2",
        cognitive_load="medium",
        preferred_window="morning",
        splittable=False,
        min_session_duration=30,
        is_sunday_eligible=True,
    )

    placed_blocks, unscheduled_tasks, diagnostics = ortools_optimizer.solve(
        tasks=[regular_1, regular_overflow, carryover],
        free_slots=[monday_slot, sunday_slot],
        horizon_start=datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc),
        config=HardConstraintConfig(transition_buffer_minutes=0, sunday_only_backlog=True),
    )

    placed_by_task = {b.reference_id: b for b in placed_blocks}
    assert placed_by_task["t1"].start_at.date() == monday
    assert placed_by_task["t3"].start_at.date() == sunday
    assert any(u.task_id == "t2" for u in unscheduled_tasks)
    assert diagnostics["hard_constraint_violations"] == 0


@pytest.mark.asyncio
async def test_scenario_7_rejected_schedule_preserves_existing_blocks(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_s7@example.com")

    async with TestAsyncSessionLocal() as db:
        u_res = await db.execute(select(User).where(User.email == "stage8_s7@example.com"))
        user = u_res.scalar_one()
        sched = Schedule(
            user_id=user.id,
            version_number=1,
            start_date=date(2026, 12, 2),
            end_date=date(2026, 12, 2),
            status="confirmed",
        )
        db.add(sched)
        await db.flush()
        committed = ScheduleBlock(
            schedule_id=sched.id,
            title="Existing Committed Block",
            block_type="TASK_SESSION",
            start_at=datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc),
            end_at=datetime(2026, 12, 2, 11, 0, tzinfo=timezone.utc),
            is_locked=False,
        )
        db.add(committed)
        await db.commit()

    # Unconfirmed / rejected proposal never overwrites existing confirmed schedule
    reject_resp = await client.post(
        "/api/v1/schedules/approve",
        json={"schedule_id": "nonexistent-rejected-proposal"},
        headers=headers,
    )
    assert reject_resp.status_code == 404

    async with TestAsyncSessionLocal() as db:
        sched_row = (await db.execute(select(Schedule).where(Schedule.status == "confirmed"))).scalar_one()
        assert sched_row.status == "confirmed"
        all_blocks = (await db.execute(select(ScheduleBlock))).scalars().all()
        assert len(all_blocks) == 1
        assert all_blocks[0].title == "Existing Committed Block"


@pytest.mark.asyncio
async def test_scenario_8_9_10_groq_outage_rate_limit_and_invalid_json(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_s8910@example.com")

    with patch.object(
        groq_service,
        "chat_completion",
        side_effect=GroqProviderError(status_code=503, message="Unable to reach the AI provider.", error_code="connection"),
    ):
        r8 = await client.post(
            "/api/v1/ai/generate-reschedule-proposal",
            json={"instruction": "Schedule important meeting"},
            headers=headers,
        )
    assert r8.status_code == 503
    async with TestAsyncSessionLocal() as db:
        tasks = (await db.execute(select(Task))).scalars().all()
        blocks = (await db.execute(select(ScheduleBlock))).scalars().all()
        assert len(tasks) == 0
        assert len(blocks) == 0

    with patch.object(
        groq_service,
        "chat_completion",
        side_effect=GroqProviderError(
            status_code=429,
            message="AI provider rate limit exceeded. Please retry shortly.",
            retry_after="7",
            error_code="rate_limit",
        ),
    ):
        r9 = await client.post(
            "/api/v1/ai/understand-input",
            json={"text": "Read book for 30m"},
            headers=headers,
        )
    assert r9.status_code == 429
    assert r9.headers.get("Retry-After") == "7"

    with pytest.raises(GroqProviderError) as bad_json_exc:
        parse_and_validate_json('{"task_name": "Missing fields"', TaskUnderstandLLMOutput)
    assert bad_json_exc.value.status_code == 502


@pytest.mark.asyncio
async def test_scenario_11_and_12_cross_user_isolation_and_duplicate_tool_guard(client: AsyncClient):
    headers_a = await _get_auth_headers(client, "stage8_user_a@example.com")
    headers_b = await _get_auth_headers(client, "stage8_user_b@example.com")

    task_a_resp = await client.post(
        "/api/v1/tasks",
        json={
            "title": "Private Task User A",
            "category": "work",
            "priority": "P1",
            "cognitive_load": "deep_work",
            "estimated_duration": 60,
        },
        headers=headers_a,
    )
    assert task_a_resp.status_code == 201
    task_a_id = task_a_resp.json()["id"]

    http_get = await client.get(f"/api/v1/tasks/{task_a_id}", headers=headers_b)
    assert http_get.status_code == 404

    async with TestAsyncSessionLocal() as db:
        user_b = (await db.execute(select(User).where(User.email == "stage8_user_b@example.com"))).scalar_one()
        with pytest.raises(ToolPermissionError):
            await tool_registry.execute_tool(
                db=db,
                user=user_b,
                tool_name="move_task_to_buffer",
                raw_arguments={"task_id": task_a_id, "remaining_duration_minutes": 15},
                allow_write=True,
            )

    dup_tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="get_current_schedule", arguments="{}"),
    )
    msg_dup_1 = SimpleNamespace(content="", tool_calls=[dup_tool_call])
    msg_dup_2 = SimpleNamespace(content="", tool_calls=[dup_tool_call])
    msg_final = SimpleNamespace(content="Done after duplicate prevention.", tool_calls=[])

    resp_1 = SimpleNamespace(choices=[SimpleNamespace(message=msg_dup_1)], usage=None, model="openai/gpt-oss-120b")
    resp_2 = SimpleNamespace(choices=[SimpleNamespace(message=msg_dup_2)], usage=None, model="openai/gpt-oss-120b")
    resp_3 = SimpleNamespace(choices=[SimpleNamespace(message=msg_final)], usage=None, model="openai/gpt-oss-120b")

    async with TestAsyncSessionLocal() as db:
        user_a = (await db.execute(select(User).where(User.email == "stage8_user_a@example.com"))).scalar_one()
        with patch.object(
            agent_orchestrator._router,
            "execute_chat",
            side_effect=[
                RoutedChatResult(
                    operation=AIOperation.AGENT_PLANNING,
                    requested_model="openai/gpt-oss-120b",
                    executed_model="openai/gpt-oss-120b",
                    tier="primary",
                    reasoning_effort_applied="high",
                    fallback_used=False,
                    latency_ms=10.0,
                    content="",
                    usage={},
                    raw_response=resp_1,
                ),
                RoutedChatResult(
                    operation=AIOperation.AGENT_PLANNING,
                    requested_model="openai/gpt-oss-120b",
                    executed_model="openai/gpt-oss-120b",
                    tier="primary",
                    reasoning_effort_applied="high",
                    fallback_used=False,
                    latency_ms=10.0,
                    content="",
                    usage={},
                    raw_response=resp_2,
                ),
                RoutedChatResult(
                    operation=AIOperation.AGENT_PLANNING,
                    requested_model="openai/gpt-oss-120b",
                    executed_model="openai/gpt-oss-120b",
                    tier="primary",
                    reasoning_effort_applied="high",
                    fallback_used=False,
                    latency_ms=10.0,
                    content="Done after duplicate prevention.",
                    usage={},
                    raw_response=resp_3,
                ),
            ],
        ):
            out = await agent_orchestrator.run(
                db=db,
                user=user_a,
                instruction="Check my tasks",
                allow_write=False,
            )

    assert len(out["tool_trace"]) == 2
    assert out["tool_trace"][1]["status"] == "duplicate_prevented"
    assert out["tool_trace"][1]["duplicate_prevented"] is True


@pytest.mark.asyncio
async def test_scenario_13_voice_upload_interruption_and_mobile_safety(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage8_s13@example.com")

    bad_wav = await client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("broken.wav", b"RIFF_TRUNCATED", "audio/wav")},
        headers=headers,
    )
    assert bad_wav.status_code == 400

    empty_wav = await client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
        headers=headers,
    )
    assert empty_wav.status_code == 400

    mobile_src = Path(__file__).resolve().parents[2] / "mobile" / "src"
    for ts_file in mobile_src.rglob("*"):
        if ts_file.suffix in {".ts", ".tsx", ".js"}:
            text = ts_file.read_text(encoding="utf-8", errors="ignore")
            assert "GROQ_API_KEY" not in text
            assert "api.groq.com" not in text
            assert "gsk_" not in text

    assistant_text = (mobile_src / "screens" / "AssistantModal.tsx").read_text(encoding="utf-8")
    assert "AbortController" in assistant_text
    assert "errorMessage" in assistant_text


def test_scenario_14_infeasible_schedule_caught_by_validator():
    sleep_windows = [(
        datetime(2026, 12, 2, 23, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 7, 0, tzinfo=timezone.utc),
    )]
    bad_block = SimpleNamespace(
        task_id="t1",
        reference_id="t1",
        block_type="TASK_SESSION",
        title="Midnight Work",
        start_at=datetime(2026, 12, 2, 23, 30, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 3, 0, 30, tzinfo=timezone.utc),
    )
    is_valid, violations = schedule_validator.validate_schedule(
        blocks=[bad_block],
        sleep_windows=sleep_windows,
        task_dependencies={},
        task_deadlines={},
        backlog_task_ids=set(),
    )
    assert is_valid is False
    assert len(violations) >= 1


@pytest.mark.asyncio
async def test_scenario_15_critical_non_downgrade_vs_safe_non_critical_fallback():
    mock_service = GroqService(
        api_key="gsk_test_mock_key_value_not_real",
        primary_model="openai/gpt-oss-120b",
        fast_model="openai/gpt-oss-20b",
        retry_config=RetryConfig(max_retries=0),
    )
    router = ModelRouter(service=mock_service)

    with patch.object(
        mock_service,
        "chat_completion",
        side_effect=GroqProviderError(status_code=503, message="Primary overloaded", error_code="connection"),
    ) as mock_chat:
        with pytest.raises(GroqProviderError):
            await router.execute_chat(
                operation=AIOperation.URGENT_INTERRUPTION,
                messages=[{"role": "user", "content": "Urgent call"}],
            )
        assert mock_chat.call_count == 1

    router_with_safe_fallback = ModelRouter(
        service=mock_service,
        policies={
            AIOperation.BASIC_CATEGORIZATION: OperationPolicy(
                operation=AIOperation.BASIC_CATEGORIZATION,
                tier="primary",
                reasoning_effort="low",
                critical=False,
                allow_fallback=True,
            )
        },
    )

    with patch.object(
        mock_service,
        "chat_completion",
        side_effect=[
            GroqProviderError(status_code=503, message="Upstream busy", error_code="connection"),
            _make_chat_response('{"ok": true}', model="openai/gpt-oss-20b"),
        ],
    ) as mock_fb:
        res = await router_with_safe_fallback.execute_chat(
            operation=AIOperation.BASIC_CATEGORIZATION,
            messages=[{"role": "user", "content": "Categorize"}],
        )
        assert res.fallback_used is True
        assert res.executed_model == "openai/gpt-oss-20b"
        assert mock_fb.call_count == 2

    with patch.object(
        mock_service,
        "chat_completion",
        side_effect=GroqProviderError(status_code=429, message="Daily quota exceeded", error_code="quota_exceeded"),
    ) as mock_quota_no_fb:
        with pytest.raises(GroqProviderError):
            await router_with_safe_fallback.execute_chat(
                operation=AIOperation.BASIC_CATEGORIZATION,
                messages=[{"role": "user", "content": "Categorize"}],
            )
        assert mock_quota_no_fb.call_count == 1


@pytest.mark.asyncio
async def test_json_validate_failed_retries_same_model_with_json_object():
    mock_service = GroqService(
        api_key="gsk_test_mock_key_value_not_real",
        primary_model="openai/gpt-oss-120b",
        fast_model="openai/gpt-oss-20b",
        retry_config=RetryConfig(max_retries=0),
    )
    router = ModelRouter(service=mock_service)

    captured_calls = []

    async def fake_chat(messages, model=None, response_format=None, **kwargs):
        captured_calls.append({"model": model, "response_format": response_format})
        if len(captured_calls) == 1:
            raise GroqProviderError(
                status_code=400,
                message="AI provider could not satisfy structured output constraints for this input.",
                error_code="json_validate_failed",
            )
        return _make_chat_response('{"extracted_items": [], "summary": "OK"}', model=model)

    with patch.object(mock_service, "chat_completion", side_effect=fake_chat):
        res = await router.execute_chat(
            operation=AIOperation.ROUTINE_PARSING,
            messages=[{"role": "user", "content": "wake up 6am sleep 11pm"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "routine_extraction", "strict": True, "schema": {"type": "object"}},
            },
        )

    assert len(captured_calls) == 2
    assert captured_calls[0]["model"] == "openai/gpt-oss-20b"
    assert captured_calls[1]["model"] == "openai/gpt-oss-20b"
    assert captured_calls[0]["response_format"]["type"] == "json_schema"
    assert captured_calls[1]["response_format"] == {"type": "json_object"}
    assert res.executed_model == "openai/gpt-oss-20b"
    assert res.fallback_used is False
