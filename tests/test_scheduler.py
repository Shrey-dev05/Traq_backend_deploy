import pytest
from datetime import date, datetime, timedelta, timezone
from httpx import AsyncClient
from app.services.schedule_validator import schedule_validator
from app.schemas.schedule import ScheduleBlockSchema

def test_independent_validator_detects_overlaps():
    t0 = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 11, 30, 11, 30, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

    # Blocks overlap between 11:00 and 11:30
    blocks = [
        ScheduleBlockSchema(
            id="b1", block_type="TASK_SESSION", title="Task 1",
            start_at=t0, end_at=t1, duration_minutes=90
        ),
        ScheduleBlockSchema(
            id="b2", block_type="TASK_SESSION", title="Task 2",
            start_at=t2, end_at=t3, duration_minutes=60
        ),
    ]

    is_valid, violations = schedule_validator.validate_schedule(
        blocks=blocks,
        sleep_windows=[],
        task_dependencies={},
        task_deadlines={},
        backlog_task_ids=set()
    )
    assert is_valid is False
    assert any("H1 Overlap" in v for v in violations)

def test_independent_validator_detects_dependency_inversion():
    t_early = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    t_mid = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    t_late = datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc)

    # Task B depends on Task A, but Task B starts at 9:00 while Task A starts at 10:00!
    blocks = [
        ScheduleBlockSchema(
            id="b_b", block_type="TASK_SESSION", reference_id="task_b", title="Child Task B",
            start_at=t_early, end_at=t_mid, duration_minutes=60
        ),
        ScheduleBlockSchema(
            id="b_a", block_type="TASK_SESSION", reference_id="task_a", title="Parent Task A",
            start_at=t_mid, end_at=t_late, duration_minutes=60
        ),
    ]

    is_valid, violations = schedule_validator.validate_schedule(
        blocks=blocks,
        sleep_windows=[],
        task_dependencies={"task_b": ["task_a"]},
        task_deadlines={},
        backlog_task_ids=set()
    )
    assert is_valid is False
    assert any("H4 Dependency" in v for v in violations)

@pytest.mark.asyncio
async def test_schedule_generation_api(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "opt_user@example.com",
        "password": "Password123!",
        "full_name": "Optimizer User"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create 2 tasks: 1 urgent P1 deep work, 1 normal P3 task
    t1 = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Urgent Security Vulnerability Patch",
        "priority": "P1",
        "cognitive_load": "deep_work",
        "estimated_duration": 90,
        "preferred_window": "morning"
    })
    assert t1.status_code == 201

    t2 = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Review Product Changelog",
        "priority": "P3",
        "cognitive_load": "light",
        "estimated_duration": 30
    })
    assert t2.status_code == 201

    # Generate Schedule Proposal
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={
        "start_date": date.today().isoformat()
    })
    assert gen_resp.status_code == 200
    proposal = gen_resp.json()

    assert proposal["validation_status"] == "VALIDATED_ZERO_VIOLATIONS"
    assert proposal["confidence_score"] > 0.5
    assert proposal["scheduled_task_count"] >= 2
    assert proposal["objective_diagnostics"]["hard_constraint_violations"] == 0

    # Confirm and activate schedule
    sched_id = proposal["schedule_id"]
    conf_resp = await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)
    assert conf_resp.status_code == 200
    assert conf_resp.json()["status"] == "confirmed"
