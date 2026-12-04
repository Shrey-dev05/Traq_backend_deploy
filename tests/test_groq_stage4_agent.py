from types import SimpleNamespace
import pytest
from httpx import AsyncClient

from app.ai.agent_orchestrator import AgentOrchestrator
from app.ai.model_router import AIOperation, RoutedChatResult
from app.ai.tool_registry import ToolPermissionError, ToolValidationError, tool_registry
from app.core.config import settings


async def _get_auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_tools_endpoint_auth_and_registry_contents(client: AsyncClient):
    unauth = await client.get("/api/v1/ai/tools")
    assert unauth.status_code == 401

    unauth_agent = await client.post("/api/v1/ai/agent", json={"instruction": "Check my schedule"})
    assert unauth_agent.status_code == 401

    headers = await _get_auth_headers(client, "stage4_tools@example.com")
    resp = await client.get("/api/v1/ai/tools", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    names = {t["name"] for t in data["tools"]}
    expected = {
        "get_user_routine",
        "get_user_commitments",
        "get_available_time",
        "get_current_schedule",
        "create_task",
        "update_task",
        "classify_task",
        "retrieve_task_memory",
        "calculate_remaining_capacity",
        "generate_schedule",
        "request_reschedule",
        "move_task_to_buffer",
        "request_user_approval",
    }
    assert expected.issubset(names)
    assert data["count"] >= 13


@pytest.mark.asyncio
async def test_unregistered_tool_and_invalid_arguments_rejected(client: AsyncClient):
    from sqlalchemy import select
    from conftest import TestAsyncSessionLocal
    from app.models.user import User

    await _get_auth_headers(client, "stage4_validation@example.com")
    async with TestAsyncSessionLocal() as db:
        res = await db.execute(select(User).where(User.email == "stage4_validation@example.com"))
        user = res.scalar_one()

        # 1. Arbitrary unregistered tool name rejected
        with pytest.raises(ToolPermissionError):
            await tool_registry.execute_tool(db, user, "execute_arbitrary_sql", {"sql": "SELECT 1"})

        # 2. Malformed JSON arguments rejected
        with pytest.raises(ToolValidationError):
            await tool_registry.execute_tool(db, user, "create_task", "{not-json")

        # 3. Invalid Pydantic field rejected
        with pytest.raises(ToolValidationError):
            await tool_registry.execute_tool(
                db, user, "create_task", {"title": "Invalid Duration", "estimated_duration": -25}
            )

        # 4. Write tool blocked when allow_write=False
        with pytest.raises(ToolPermissionError):
            await tool_registry.execute_tool(
                db,
                user,
                "create_task",
                {"title": "Blocked Write", "estimated_duration": 30},
                allow_write=False,
            )


@pytest.mark.asyncio
async def test_cross_user_tool_ownership_enforcement(client: AsyncClient):
    from sqlalchemy import select
    from conftest import TestAsyncSessionLocal
    from app.models.user import User

    headers_a = await _get_auth_headers(client, "stage4_owner_a@example.com")
    await _get_auth_headers(client, "stage4_attacker_b@example.com")

    task_resp = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "Confidential Strategy Doc", "estimated_duration": 60},
    )
    task_id = task_resp.json()["id"]

    async with TestAsyncSessionLocal() as db:
        res_b = await db.execute(select(User).where(User.email == "stage4_attacker_b@example.com"))
        user_b = res_b.scalar_one()

        with pytest.raises(ToolPermissionError):
            await tool_registry.execute_tool(
                db, user_b, "update_task", {"task_id": task_id, "title": "Tampered"}
            )

        with pytest.raises(ToolPermissionError):
            await tool_registry.execute_tool(
                db, user_b, "move_task_to_buffer", {"task_id": task_id}
            )

    # Confirm User A's task remained intact
    get_a = await client.get(f"/api/v1/tasks/{task_id}", headers=headers_a)
    assert get_a.status_code == 200
    assert get_a.json()["title"] == "Confidential Strategy Doc"


@pytest.mark.asyncio
async def test_duplicate_tool_call_prevention_and_bounded_loop(client: AsyncClient):
    from sqlalchemy import select
    from conftest import TestAsyncSessionLocal
    from app.models.user import User
    from app.models.task import Task

    await _get_auth_headers(client, "stage4_loop@example.com")

    class LoopingRouter:
        async def execute_chat(self, **kwargs):
            tc = SimpleNamespace(
                id="call_repeat_1",
                function=SimpleNamespace(
                    name="create_task",
                    arguments='{"title": "Repeated Task", "estimated_duration": 30}',
                ),
            )
            raw = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )
            return RoutedChatResult(
                operation=AIOperation.AGENT_PLANNING,
                requested_model=settings.GROQ_PRIMARY_MODEL,
                executed_model=settings.GROQ_PRIMARY_MODEL,
                tier="primary",
                reasoning_effort_applied="medium",
                fallback_used=False,
                latency_ms=10.0,
                content="",
                usage={"total_tokens": 50},
                raw_response=raw,
            )

    orchestrator = AgentOrchestrator(router=LoopingRouter(), registry=tool_registry)

    async with TestAsyncSessionLocal() as db:
        res_u = await db.execute(select(User).where(User.email == "stage4_loop@example.com"))
        user = res_u.scalar_one()

        result = await orchestrator.run(
            db=db,
            user=user,
            instruction="Create task once",
            max_iterations=3,
        )

        assert result["termination_reason"] == "max_iterations_reached"
        assert result["iterations_used"] == 3
        statuses = [t["status"] for t in result["tool_trace"]]
        assert statuses[0] == "executed"
        assert statuses[1] == "duplicate_prevented"
        assert statuses[2] == "duplicate_prevented"

        # Verify task was created ONLY ONCE despite 3 repeated calls
        tasks_res = await db.execute(select(Task).where(Task.user_id == user.id))
        assert len(tasks_res.scalars().all()) == 1


@pytest.mark.asyncio
async def test_live_agent_inspects_routine_and_availability(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage4_live_read@example.com")

    # Seed a routine so the agent returns real user data
    await client.post(
        "/api/v1/routines",
        headers=headers,
        json={
            "name": "Morning Deep Work",
            "start_time": "09:00",
            "end_time": "11:30",
            "flexibility": "FIXED",
            "is_protected": True,
        },
    )

    resp = await client.post(
        "/api/v1/ai/agent",
        headers=headers,
        json={
            "instruction": "Check my current routines and tell me how many usable free minutes I have today. Do not create any tasks.",
            "max_iterations": 5,
            "allow_write": False,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["termination_reason"] == "completed"
    assert len(data["tool_trace"]) >= 1
    called_tools = {item["tool_name"] for item in data["tool_trace"]}
    assert called_tools.intersection({"get_user_routine", "get_available_time", "calculate_remaining_capacity"})
    assert len(data["reply"]) > 0
    assert any(settings.GROQ_PRIMARY_MODEL in m for m in data["models_used"])


@pytest.mark.asyncio
async def test_live_agent_creates_validated_task_and_writes_audit_log(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage4_live_write@example.com")

    resp = await client.post(
        "/api/v1/ai/agent",
        headers=headers,
        json={
            "instruction": "Create a P2 study task titled 'Review Graph Algorithms' with duration 45 minutes for the afternoon.",
            "max_iterations": 5,
            "allow_write": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["termination_reason"] == "completed"
    assert any(t["tool_name"] == "create_task" and t["status"] == "executed" for t in data["tool_trace"])

    # Verify task actually persisted in PostgreSQL/SQLite for this user
    tasks_resp = await client.get("/api/v1/tasks", headers=headers)
    assert tasks_resp.status_code == 200
    tasks = tasks_resp.json()
    assert any("graph" in t["title"].lower() and t["estimated_duration"] == 45 for t in tasks)

    # Verify audit log recorded tool execution without secrets
    audit_resp = await client.get("/api/v1/agent/audit-log", headers=headers)
    assert audit_resp.status_code == 200
    assert any(item["tool_called"] == "create_task" for item in audit_resp.json())
    assert "gsk_" not in audit_resp.text


@pytest.mark.asyncio
async def test_remaining_registry_tools_execute_via_backend_services(client: AsyncClient):
    from sqlalchemy import select
    from conftest import TestAsyncSessionLocal
    from app.models.user import User

    headers = await _get_auth_headers(client, "stage4_all_tools@example.com")
    await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"title": "Prepare architecture slides", "estimated_duration": 60, "priority": "P1"},
    )

    async with TestAsyncSessionLocal() as db:
        res_u = await db.execute(select(User).where(User.email == "stage4_all_tools@example.com"))
        user = res_u.scalar_one()

        cap = await tool_registry.execute_tool(db, user, "calculate_remaining_capacity", {})
        assert cap["pending_workload_minutes"] == 60
        assert "usable_capacity_minutes" in cap

        sched = await tool_registry.execute_tool(db, user, "generate_schedule", {})
        assert sched["validation_status"] == "VALIDATED_ZERO_VIOLATIONS"
        assert sched["requires_user_confirmation"] is True

        resched = await tool_registry.execute_tool(
            db, user, "request_reschedule", {"interruption_text": "Urgent production sync for 30 minutes at 3 PM"}
        )
        assert "action_id" in resched
        assert resched["status"] == "pending_approval"

        mem = await tool_registry.execute_tool(db, user, "retrieve_task_memory", {})
        assert mem["count"] == 0

        approval = await tool_registry.execute_tool(
            db,
            user,
            "request_user_approval",
            {"action_summary": "Approve shifting low-priority chore", "operation_type": "reschedule"},
        )
        assert approval["approval_requested"] is True
        assert approval["status"] == "pending_approval"
