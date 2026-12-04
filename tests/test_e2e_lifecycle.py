import pytest
from datetime import datetime, date, time, timedelta, timezone
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_full_golden_journey_e2e(client: AsyncClient):
    """
    Comprehensive End-to-End Golden Journey Test.
    Executes the entire user lifecycle across all system capabilities (Phases 00 - 09).
    """

    # ---------------------------------------------------------
    # Step 1: User Identity, Registration & Authentication (Phase 01)
    # ---------------------------------------------------------
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "golden_journey_hero@example.com",
        "password": "SecurePassword123!"
    })
    assert signup_resp.status_code == 201
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Verify Profile & Security Headers
    me_resp = await client.get("/api/v1/auth/me", headers=headers)
    assert me_resp.status_code == 200
    assert me_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert me_resp.headers.get("X-Frame-Options") == "DENY"

    # ---------------------------------------------------------
    # Step 2: AI Routine Intake & Weekly Schedule Calibration (Phase 02)
    # ---------------------------------------------------------
    routine_text = (
        "I wake up at 7:00 AM and sleep at 11:00 PM. "
        "I have a gym session on Monday, Wednesday, Friday from 8:00 AM to 9:00 AM."
    )
    extract_resp = await client.post(
        "/api/v1/routines/extract-from-text",
        headers=headers,
        json={"text": routine_text, "timezone": "UTC"}
    )
    assert extract_resp.status_code == 200
    extract_data = extract_resp.json()
    extracted_items = extract_data["extracted_items"]
    assert len(extracted_items) >= 1

    # Format items for batch-activate
    items_to_activate = []
    for item in extracted_items:
        days = item.get("days_of_week") or [1]
        for d in days:
            items_to_activate.append({
                "name": item["name"],
                "start_time": item["start_time"],
                "end_time": item["end_time"],
                "flexibility": item.get("routine_type") or "FIXED",
                "is_protected": item.get("is_protected", True),
                "day_of_week": d
            })

    # Batch activate routines
    activate_resp = await client.post(
        "/api/v1/routines/batch-activate",
        headers=headers,
        json={"items": items_to_activate, "replace_existing": True}
    )
    assert activate_resp.status_code == 201

    # ---------------------------------------------------------
    # Step 3: Availability & Non-Double-Counting Intervals (Phase 03)
    # ---------------------------------------------------------
    avail_resp = await client.get("/api/v1/availability", headers=headers)
    assert avail_resp.status_code == 200
    avail_data = avail_resp.json()
    assert avail_data["total_usable_work_minutes"] > 0
    assert len(avail_data["days"]) >= 1

    # ---------------------------------------------------------
    # Step 4: Task Intake, Subtask Breakdown & Prioritization (Phase 03)
    # ---------------------------------------------------------
    task_resp = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Build Distributed Event Stream Architecture",
        "estimated_duration": 90,
        "cognitive_load": "deep_work",
        "priority": "P1"
    })
    assert task_resp.status_code == 201
    task_id = task_resp.json()["id"]

    # Natural Language Intake
    nlp_task = await client.post("/api/v1/tasks/extract-from-text", headers=headers, json={
        "text": "Review security audit report tomorrow for 60 mins P1"
    })
    assert nlp_task.status_code == 200
    assert "Review security audit report" in nlp_task.json()["title"]

    # ---------------------------------------------------------
    # Step 5: Constraint Optimization & Schedule Confirmation (Phase 04)
    # ---------------------------------------------------------
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    assert gen_resp.status_code == 200
    proposal = gen_resp.json()
    assert proposal["confidence_score"] > 0
    sched_id = proposal["schedule_id"]

    # Confirm schedule atomically
    conf_resp = await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)
    assert conf_resp.status_code == 200
    assert conf_resp.json()["status"] == "confirmed"

    # ---------------------------------------------------------
    # Step 6: Task Session Lifecycle & Persistent Memory (Phase 05)
    # ---------------------------------------------------------
    session_log = await client.post(f"/api/v1/tasks/{task_id}/progress", headers=headers, json={
        "completion_state": "PARTIALLY_COMPLETED",
        "remaining_duration_minutes": 45,
        "session_notes": "Completed initial partitioning"
    })
    assert session_log.status_code == 200
    log_data = session_log.json()
    assert log_data["task_id"] == task_id # ID strictly preserved!

    # ---------------------------------------------------------
    # Step 7: Saturday Review & Sunday Recovery Rule (Phase 05)
    # ---------------------------------------------------------
    sat_resp = await client.post("/api/v1/task-memory/saturday-review", headers=headers)
    assert sat_resp.status_code == 200
    assert "scheduled_backlog_items" in sat_resp.json()
    assert "sunday_date" in sat_resp.json()

    # ---------------------------------------------------------
    # Step 8: Mid-Day Rescheduling, Side-by-Side Diff & Rollback (Phase 06)
    # ---------------------------------------------------------
    interruption_prompt = "Emergency incident response meeting at 3:00 PM for 1 hour"
    agent_prop = await client.post(
        "/api/v1/agent/interruption",
        headers=headers,
        json={"text": interruption_prompt}
    )
    assert agent_prop.status_code == 200
    prop_data = agent_prop.json()
    assert prop_data["permission_tier"] == "APPROVAL_REQUIRED"
    assert "diff" in prop_data
    action_id = prop_data["action_id"]

    # Idempotent approval
    appr_resp = await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": "hero-golden-key-1"}
    )
    assert appr_resp.status_code == 200
    assert appr_resp.json()["status"] == "executed"

    # Rollback verification
    rb_resp = await client.post(
        f"/api/v1/agent/actions/{action_id}/rollback",
        headers=headers
    )
    assert rb_resp.status_code == 200
    assert rb_resp.json()["status"] == "rolled_back"

    # ---------------------------------------------------------
    # Step 9: Productivity Intelligence & Duration Calibration (Phase 07)
    # ---------------------------------------------------------
    prod_prof = await client.get("/api/v1/productivity/profile", headers=headers)
    assert prod_prof.status_code == 200
    assert prod_prof.json()["chronotype"] in ["morning_lark", "night_owl", "biphasic", "steady"]

    cal_task = await client.get(f"/api/v1/productivity/calibrate-task/{task_id}", headers=headers)
    assert cal_task.status_code == 200
    assert cal_task.json()["calibrated_duration"] > 0

    # ---------------------------------------------------------
    # Step 10: Multimodal Intake & External Calendar Sync (Phase 08)
    # ---------------------------------------------------------
    intake_resp = await client.post(
        "/api/v1/integrations/multimodal/intake",
        headers=headers,
        json={"raw_text": "AI Workshop - Tue, Thu 10:00 AM - 11:30 AM", "document_type": "timetable"}
    )
    assert intake_resp.status_code == 200
    assert intake_resp.json()["total_items_extracted"] >= 1

    cal_conn = await client.post(
        "/api/v1/integrations/calendar/connect",
        headers=headers,
        json={"provider": "google_calendar", "account_email": "golden_hero@gmail.com", "sync_mode": "two_way"}
    )
    assert cal_conn.status_code == 200

    # ---------------------------------------------------------
    # Step 11: What-If Simulation Sandbox & Burnout Guard (Phase 09)
    # ---------------------------------------------------------
    sim_resp = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers,
        json={"scenario_text": "What if I take Friday afternoon off from 1pm to 5pm?"}
    )
    assert sim_resp.status_code == 200
    assert sim_resp.json()["feasibility"] in ["FEASIBLE", "AT_RISK"]

    burnout_chk = await client.get("/api/v1/simulation/burnout/check", headers=headers)
    assert burnout_chk.status_code == 200
    assert len(burnout_chk.json()["days_evaluated"]) == 7

    # ---------------------------------------------------------
    # Golden Journey Concluded Successfully!
    # ---------------------------------------------------------
