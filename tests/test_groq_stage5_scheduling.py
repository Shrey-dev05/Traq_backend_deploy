from datetime import date, datetime, timedelta, timezone
import pytest
from httpx import AsyncClient

from app.core.config import settings
from app.scheduling.constraints import FreeSlot, HardConstraintConfig, SchedulingTaskSpec
from app.scheduling.optimizer import ortools_optimizer


async def _get_auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_ortools_enforces_dependencies_and_transition_buffers():
    horizon_start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    slot = FreeSlot(
        slot_index=0,
        target_date=date(2026, 12, 1),
        start_at=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc),
        duration_minutes=240,
        is_sunday=False,
        time_of_day="morning",
    )

    # Task B has P1 priority, but depends on Task A (P3)
    task_a = SchedulingTaskSpec(
        task_id="task-a",
        title="Task A Prerequisite",
        duration_minutes=60,
        priority="P3",
        cognitive_load="medium",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        dependencies=[],
    )
    task_b = SchedulingTaskSpec(
        task_id="task-b",
        title="Task B Dependent",
        duration_minutes=45,
        priority="P1",
        cognitive_load="deep_work",
        preferred_window="morning",
        splittable=False,
        min_session_duration=30,
        dependencies=["task-a"],
    )

    blocks, unscheduled, diag = ortools_optimizer.solve(
        tasks=[task_b, task_a],
        free_slots=[slot],
        horizon_start=horizon_start,
        config=HardConstraintConfig(transition_buffer_minutes=15),
    )

    assert diag["solver_engine"] == "OR-Tools-CP-SAT"
    assert len(unscheduled) == 0
    assert len(blocks) == 2

    blk_a = next(b for b in blocks if b.reference_id == "task-a")
    blk_b = next(b for b in blocks if b.reference_id == "task-b")
    assert blk_b.start_at >= blk_a.end_at + timedelta(minutes=15)


def test_ortools_strict_sunday_only_recovery_rule():
    sunday = date(2026, 12, 6)  # Sunday
    horizon_start = datetime.combine(sunday, datetime.min.time(), tzinfo=timezone.utc)
    sunday_slot = FreeSlot(
        slot_index=0,
        target_date=sunday,
        start_at=datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 6, 13, 0, tzinfo=timezone.utc),
        duration_minutes=180,
        is_sunday=True,
        time_of_day="morning",
    )

    new_optional = SchedulingTaskSpec(
        task_id="new-opt",
        title="Brand New Optional Task",
        duration_minutes=60,
        priority="P1",
        cognitive_load="medium",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        is_sunday_eligible=False,
    )
    carried_backlog = SchedulingTaskSpec(
        task_id="backlog-1",
        title="Carried Over Weekly Task",
        duration_minutes=60,
        priority="P2",
        cognitive_load="medium",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        is_sunday_eligible=True,
    )

    blocks, unscheduled, diag = ortools_optimizer.solve(
        tasks=[new_optional, carried_backlog],
        free_slots=[sunday_slot],
        horizon_start=horizon_start,
        config=HardConstraintConfig(sunday_only_backlog=True),
    )

    assert [b.reference_id for b in blocks] == ["backlog-1"]
    assert [u.task_id for u in unscheduled] == ["new-opt"]
    assert "sunday" in unscheduled[0].reason.lower()


def test_ortools_reports_infeasible_deadline_instead_of_inventing_schedule():
    horizon_start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    slot = FreeSlot(
        slot_index=0,
        target_date=date(2026, 12, 1),
        start_at=datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc),
        duration_minutes=120,
        is_sunday=False,
        time_of_day="afternoon",
    )
    impossible_task = SchedulingTaskSpec(
        task_id="impossible",
        title="Past Deadline Task",
        duration_minutes=60,
        priority="P1",
        cognitive_load="deep_work",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        deadline=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
    )

    blocks, unscheduled, diag = ortools_optimizer.solve(
        tasks=[impossible_task],
        free_slots=[slot],
        horizon_start=horizon_start,
    )
    assert len(blocks) == 0
    assert len(unscheduled) == 1
    assert diag["feasibility"] == "PARTIAL_OVERFLOW"


@pytest.mark.asyncio
async def test_stage5_endpoints_require_authentication(client: AsyncClient):
    assert (await client.post("/api/v1/ai/handle-interruption", json={"text": "Emergency sync"})).status_code == 401
    assert (await client.post("/api/v1/ai/generate-reschedule-proposal", json={"instruction": "Write tests 45m"})).status_code == 401
    assert (await client.post("/api/v1/schedules/optimize", json={})).status_code == 401
    assert (await client.post("/api/v1/schedules/approve", json={"schedule_id": "abc"})).status_code == 401


@pytest.mark.asyncio
async def test_live_ai_reschedule_proposal_flows_into_ortools_and_approves(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage5_ortools_flow@example.com")

    resp = await client.post(
        "/api/v1/ai/generate-reschedule-proposal",
        headers=headers,
        json={
            "instruction": "Finish distributed systems lab for 90 minutes tomorrow before evening, P1 urgent",
            "apply_minimum_disruption": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["extracted_task"] is not None
    assert data["extracted_task"]["duration_minutes"] == 90
    assert data["created_task_id"] is not None

    sched = data["schedule_proposal"]
    assert sched["validation_status"] == "VALIDATED_ZERO_VIOLATIONS"
    assert sched["objective_diagnostics"]["solver_engine"] == "OR-Tools-CP-SAT"
    assert sched["scheduled_task_count"] >= 1

    # Approve via /schedules/approve
    appr = await client.post(
        "/api/v1/schedules/approve",
        headers=headers,
        json={"schedule_id": sched["schedule_id"]},
    )
    assert appr.status_code == 200
    assert appr.json()["status"] == "confirmed"


@pytest.mark.asyncio
async def test_live_ai_handle_interruption_and_sleep_conflict_analysis(client: AsyncClient):
    headers = await _get_auth_headers(client, "stage5_interrupt@example.com")

    # 1. Valid daytime interruption
    resp = await client.post(
        "/api/v1/ai/handle-interruption",
        headers=headers,
        json={"text": "Urgent production incident call at 3:00 PM for 45 minutes"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert settings.GROQ_PRIMARY_MODEL in data["model_used"]
    assert data["interpretation"]["duration_minutes"] == 45
    assert data["interpretation"]["start_time_hhmm"] == "15:00"
    assert data["interpretation"]["is_fixed_appointment"] is True
    assert data["proposal"]["diff"]["added_count"] == 1
    assert data["proposal"]["diff"]["is_feasible"] is True

    # 2. Conflict during protected sleep window -> validator catches H2 Sleep Violation
    #    and Groq conflict analysis returns concrete resolution options
    conflict_resp = await client.post(
        "/api/v1/ai/handle-interruption",
        headers=headers,
        json={"text": "Urgent server maintenance at 2:00 AM for 60 minutes"},
    )
    assert conflict_resp.status_code == 200, conflict_resp.text
    c_data = conflict_resp.json()
    assert c_data["proposal"]["diff"]["is_feasible"] is False
    assert c_data["proposal"]["diff"]["conflict_explanation"] is not None
    assert len(c_data["proposal"]["diff"]["resolution_options"]) >= 1
