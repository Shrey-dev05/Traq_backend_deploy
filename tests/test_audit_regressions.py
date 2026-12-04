from datetime import date, datetime, time, timedelta, timezone
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.main import app
from app.db.session import get_db
from app.ai.task_understanding import task_understanding_service
from app.models.routine import RoutineItem
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task_backlog import TaskBacklog
from app.models.user import User, UserPreference
from app.scheduling.constraints import (
    FreeSlot,
    HardConstraintConfig,
    SchedulingTaskSpec,
    extract_task_time_intent,
)
from app.scheduling.optimizer import ortools_optimizer
from app.services.availability_service import AvailabilityEngine


async def _auth_headers(client: AsyncClient, email: str, password: str = "StrongPass123!") -> dict:
    signup = await client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": password, "timezone": "UTC"},
    )
    if signup.status_code == 201:
        return {"Authorization": f"Bearer {signup.json()['access_token']}"}
    login = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def _next_monday_or_weekday() -> date:
    d = date.today() + timedelta(days=1)
    while d.weekday() >= 5:  # Mon-Fri (avoid Sunday catch-up policy)
        d += timedelta(days=1)
    return d


@pytest.mark.asyncio
async def test_auth_and_preferences_validation(client: AsyncClient):
    # >72 UTF-8 bytes password rejected cleanly with 422
    long_pw = "p" * 73
    bad_pw = await client.post(
        "/api/v1/auth/signup",
        json={"email": "audit_pw73@example.com", "password": long_pw},
    )
    assert bad_pw.status_code == 422

    # Invalid timezone rejected with 422
    bad_tz = await client.post(
        "/api/v1/auth/signup",
        json={"email": "audit_tz@example.com", "password": "Password123!", "timezone": "Mars/Olympus"},
    )
    assert bad_tz.status_code == 422

    # Duplicate email returns 409 Conflict
    ok = await client.post(
        "/api/v1/auth/signup",
        json={"email": "audit_dup@example.com", "password": "Password123!", "timezone": "UTC"},
    )
    assert ok.status_code == 201
    dup = await client.post(
        "/api/v1/auth/signup",
        json={"email": "audit_dup@example.com", "password": "Password123!", "timezone": "UTC"},
    )
    assert dup.status_code == 409

    headers = {"Authorization": f"Bearer {ok.json()['access_token']}"}

    # Explicit null on non-nullable fields does not crash or erase existing preference
    null_pref = await client.put(
        "/api/v1/auth/preferences",
        headers=headers,
        json={"min_break_between_tasks": None, "sunday_recovery_enabled": False},
    )
    assert null_pref.status_code == 200
    body = null_pref.json()
    assert body["min_break_between_tasks"] is not None
    assert body["sunday_recovery_enabled"] is False

    # Out-of-bounds focus cap rejected cleanly
    oob = await client.put(
        "/api/v1/auth/preferences",
        headers=headers,
        json={"max_daily_focus_minutes": 2000},
    )
    assert oob.status_code == 422


@pytest.mark.asyncio
async def test_tasks_dependencies_and_completion_cleanup(client: AsyncClient):
    headers_a = await _auth_headers(client, "audit_task_a@example.com")
    headers_b = await _auth_headers(client, "audit_task_b@example.com")

    # Whitespace-only title rejected
    blank = await client.post("/api/v1/tasks", headers=headers_a, json={"title": "   ", "estimated_duration": 30})
    assert blank.status_code == 422

    # Create task for User B and verify User A cannot depend on it
    b_task = await client.post("/api/v1/tasks", headers=headers_b, json={"title": "B Private", "estimated_duration": 30})
    assert b_task.status_code == 201
    b_id = b_task.json()["id"]

    cross_dep = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "A Illegal Dep", "estimated_duration": 30, "dependencies": [b_id]},
    )
    assert cross_dep.status_code in (400, 404, 422)

    # Create User A task, verify self-dependency rejected, generate+confirm, then complete via PUT
    a_task = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "A Deliverable", "estimated_duration": 60, "priority": "P1"},
    )
    assert a_task.status_code == 201
    a_id = a_task.json()["id"]

    self_dep = await client.put(f"/api/v1/tasks/{a_id}", headers=headers_a, json={"dependencies": [a_id]})
    assert self_dep.status_code in (400, 422)

    # Delete missing subtask returns 404
    missing_sub = await client.delete(f"/api/v1/tasks/{a_id}/subtasks/nonexistent-sub", headers=headers_a)
    assert missing_sub.status_code == 404

    target_d = _next_monday_or_weekday().isoformat()
    gen = await client.post(
        "/api/v1/schedules/optimize",
        headers=headers_a,
        json={"start_date": target_d, "end_date": target_d, "respect_current_time": False},
    )
    assert gen.status_code == 200
    sched_id = gen.json()["schedule_id"]
    conf = await client.post("/api/v1/schedules/approve", headers=headers_a, json={"schedule_id": sched_id})
    assert conf.status_code == 200

    # Mark task completed via PUT /tasks/{id}; remaining_effort -> 0 and confirmed block removed
    done = await client.put(f"/api/v1/tasks/{a_id}", headers=headers_a, json={"status": "completed"})
    assert done.status_code == 200
    assert done.json()["remaining_effort"] == 0

    async for db_session in app.dependency_overrides[get_db]():
        blk_res = await db_session.execute(
            select(ScheduleBlock).where(ScheduleBlock.schedule_id == sched_id, ScheduleBlock.reference_id == a_id)
        )
        assert blk_res.scalars().all() == []
        break


@pytest.mark.asyncio
async def test_cross_midnight_routine_and_sunday_disabled(client: AsyncClient):
    headers = await _auth_headers(client, "audit_overnight@example.com")
    me = await client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    user_id = me.json()["id"]

    target_d = _next_monday_or_weekday()
    # app_weekday for python date.weekday(): Sun=0..Sat=6 -> (weekday+1)%7
    app_wd = (target_d.weekday() + 1) % 7
    rt = await client.post(
        "/api/v1/routines",
        headers=headers,
        json={
            "name": "Overnight On-Call Shift",
            "category": "wake_sleep",
            "routine_type": "FIXED",
            "day_of_week": app_wd,
            "start_time": "22:00",
            "end_time": "02:00",
            "is_protected": True,
        },
    )
    assert rt.status_code == 201

    async for db_session in app.dependency_overrides[get_db]():
        user_res = await db_session.execute(select(User).where(User.id == user_id))
        user = user_res.scalar_one()
        engine = AvailabilityEngine()
        day0 = await engine.calculate_day_capacity(db_session, user, target_d)
        day1 = await engine.calculate_day_capacity(db_session, user, target_d + timedelta(days=1))

        latest_end_min = max(
            (iv.end_at.hour * 60 + iv.end_at.minute) for iv in day0.free_intervals
        )
        assert latest_end_min <= 21 * 60 + 45  # 22:00 minus 15m protected buffer

        assert all(iv.start_at.hour >= 7 or iv.start_at.hour >= 2 for iv in day1.free_intervals)
        pref_res = await db_session.execute(select(UserPreference).where(UserPreference.user_id == user_id))
        pref = pref_res.scalar_one()
        pref.default_sleep_start = "14:00"
        pref.default_sleep_end = "18:00"
        await db_session.commit()

        day1_after = await engine.calculate_day_capacity(db_session, user, target_d + timedelta(days=1))
        earliest_min = min(
            (iv.start_at.hour * 60 + iv.start_at.minute) for iv in day1_after.free_intervals
        )
        assert earliest_min >= 135  # 02:00 + 15m protected buffer = 02:15 (135 mins)
        break

    # Disabling Sunday catch-up enforces policy cleanly on saturday-review
    await client.put(
        "/api/v1/auth/preferences",
        headers=headers,
        json={"sunday_recovery_enabled": False},
    )
    sat_rev = await client.post("/api/v1/task-memory/saturday-review", headers=headers)
    assert sat_rev.status_code in (200, 400)
    if sat_rev.status_code == 200:
        assert sat_rev.json().get("scheduled_count", 0) == 0


@pytest.mark.asyncio
async def test_adaptation_propose_approve_rollback_and_cascade(client: AsyncClient):
    headers = await _auth_headers(client, "audit_adapt@example.com")
    t1 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Deep Design", "estimated_duration": 60, "priority": "P1"})
    t2 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Code Review", "estimated_duration": 60, "priority": "P2"})
    assert t1.status_code == 201 and t2.status_code == 201

    target_d = _next_monday_or_weekday().isoformat()
    # Commit consecutive blocks starting at 14:00 and 15:15
    commit_res = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d,
            "conflict_strategy": "auto_reschedule",
            "blocks": [
                {
                    "task_id": t1.json()["id"],
                    "title": "Deep Design",
                    "start_at": f"{target_d}T14:00:00Z",
                    "end_at": f"{target_d}T15:00:00Z",
                },
                {
                    "task_id": t2.json()["id"],
                    "title": "Code Review",
                    "start_at": f"{target_d}T15:15:00Z",
                    "end_at": f"{target_d}T16:15:00Z",
                },
            ],
        },
    )
    assert commit_res.status_code == 200
    before_cur = await client.get("/api/v1/schedules/current", headers=headers)
    before_version = before_cur.json()["version_number"]

    # Interruption right on top of Deep Design forces cascade over Code Review too
    prop = await client.post(
        "/api/v1/agent/interruption",
        headers=headers,
        json={"text": "Urgent incident call at 2:00 PM for 60 minutes", "target_date": target_d},
    )
    assert prop.status_code == 200
    action_id = prop.json()["action_id"]

    appr1 = await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": f"approve-{action_id}"},
    )
    assert appr1.status_code == 200
    v_after = appr1.json()["active_schedule_version"]
    assert v_after > before_version

    # Idempotent replay matches exact version
    appr2 = await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": f"approve-{action_id}"},
    )
    assert appr2.status_code == 200
    assert appr2.json()["active_schedule_version"] == v_after

    # Verify approved schedule blocks do not collide on target_d
    after_cur = await client.get("/api/v1/schedules/current", headers=headers)
    day_blocks = sorted(
        [b for b in after_cur.json()["blocks"] if b["start_at"][:10] == target_d],
        key=lambda b: b["start_at"],
    )
    for idx in range(len(day_blocks) - 1):
        assert day_blocks[idx]["end_at"] <= day_blocks[idx + 1]["start_at"]

    # Rollback restores baseline version
    rb = await client.post(f"/api/v1/agent/actions/{action_id}/rollback", headers=headers)
    assert rb.status_code == 200
    assert rb.json()["reverted_to_schedule_version"] == before_version

    # Nonexistent rollback returns 404
    missing_rb = await client.post("/api/v1/agent/actions/missing-id/rollback", headers=headers)
    assert missing_rb.status_code == 404


@pytest.mark.asyncio
async def test_simulation_cascading_shifts_and_apply(client: AsyncClient):
    headers = await _auth_headers(client, "audit_sim@example.com")
    t1 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Sprint Planning", "estimated_duration": 60})
    t2 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Write Tests", "estimated_duration": 60})
    target_d = _next_monday_or_weekday().isoformat()

    await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d,
            "conflict_strategy": "auto_reschedule",
            "blocks": [
                {"task_id": t1.json()["id"], "title": "Sprint Planning", "start_at": f"{target_d}T14:00:00Z", "end_at": f"{target_d}T15:00:00Z"},
                {"task_id": t2.json()["id"], "title": "Write Tests", "start_at": f"{target_d}T15:15:00Z", "end_at": f"{target_d}T16:15:00Z"},
            ],
        },
    )

    sim = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers,
        json={"scenario_text": "Add 2h client meeting at 2pm", "target_date": target_d},
    )
    assert sim.status_code == 200
    sim_id = sim.json()["simulation_id"]

    applied = await client.post("/api/v1/simulation/what-if/apply", headers=headers, json={"simulation_id": sim_id})
    assert applied.status_code == 200

    cur = await client.get("/api/v1/schedules/current", headers=headers)
    day_blocks = sorted(
        [b for b in cur.json()["blocks"] if b["start_at"][:10] == target_d],
        key=lambda b: b["start_at"],
    )
    for idx in range(len(day_blocks) - 1):
        assert day_blocks[idx]["end_at"] <= day_blocks[idx + 1]["start_at"]


@pytest.mark.asyncio
async def test_calibration_bounds_and_idempotent_heatmap(client: AsyncClient):
    headers = await _auth_headers(client, "audit_calib@example.com")

    bad_chrono = await client.put(
        "/api/v1/productivity/profile",
        headers=headers,
        json={"chronotype": "midnight_owl_invalid"},
    )
    assert bad_chrono.status_code in (400, 422)

    ok_prof = await client.put(
        "/api/v1/productivity/profile",
        headers=headers,
        json={
            "chronotype": "morning_lark",
            "focus_windows": [{"start": "08:30", "end": "12:00", "label": "Deep Peak"}],
        },
    )
    assert ok_prof.status_code == 200

    # Complete 1 task and run recalibration twice; heatmap counts must not inflate
    t = await client.post("/api/v1/tasks", headers=headers, json={"title": "Log Calibration", "estimated_duration": 30})
    tid = t.json()["id"]
    prog = await client.post(
        f"/api/v1/tasks/{tid}/progress",
        headers=headers,
        json={"completion_state": "COMPLETED", "actual_duration_minutes": 35},
    )
    assert prog.status_code == 200

    r1 = await client.post("/api/v1/productivity/recalibrate", headers=headers)
    r2 = await client.post("/api/v1/productivity/recalibrate", headers=headers)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["hourly_completion_heatmap"] == r2.json()["hourly_completion_heatmap"]


@pytest.mark.asyncio
async def test_postponement_decompose_preserves_remainder_and_valid_status(client: AsyncClient):
    headers = await _auth_headers(client, "audit_remedy@example.com")
    t = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={"title": "Long Spec Document", "estimated_duration": 75, "priority": "P2"},
    )
    assert t.status_code == 201
    tid = t.json()["id"]

    rem = await client.post(
        "/api/v1/productivity/postponement-remedy",
        headers=headers,
        json={"task_id": tid, "remedy_type": "DECOMPOSE_30M"},
    )
    assert rem.status_code == 200

    # GET /tasks must return 200 (parent never left with invalid status "archived")
    tasks_res = await client.get("/api/v1/tasks", headers=headers)
    assert tasks_res.status_code == 200
    all_tasks = tasks_res.json()
    children = [x for x in all_tasks if "Long Spec Document (" in x["title"]]
    assert sum(x["estimated_duration"] for x in children) == 75
    parent = next(x for x in all_tasks if x["id"] == tid)
    assert parent["status"] == "completed"


@pytest.mark.asyncio
async def test_partial_completion_resize_and_burnout_no_duplicate(client: AsyncClient):
    headers = await _auth_headers(client, "audit_partial@example.com")
    t1 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Part Work", "estimated_duration": 45})
    t2 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Next Meeting", "estimated_duration": 45})
    target_d = _next_monday_or_weekday().isoformat()

    await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d,
            "conflict_strategy": "auto_reschedule",
            "blocks": [
                {"task_id": t1.json()["id"], "title": "Part Work", "start_at": f"{target_d}T10:00:00Z", "end_at": f"{target_d}T10:45:00Z"},
                {"task_id": t2.json()["id"], "title": "Next Meeting", "start_at": f"{target_d}T11:00:00Z", "end_at": f"{target_d}T11:45:00Z"},
            ],
        },
    )

    # Partially complete Part Work with 90m remaining -> must NOT overlap Next Meeting at 11:00!
    prog = await client.post(
        f"/api/v1/tasks/{t1.json()['id']}/progress",
        headers=headers,
        json={"completion_state": "PARTIALLY_COMPLETED", "actual_duration_minutes": 15, "remaining_duration_minutes": 90},
    )
    assert prog.status_code == 200

    cur = await client.get("/api/v1/schedules/current", headers=headers)
    blks = sorted(cur.json()["blocks"], key=lambda b: b["start_at"])
    for idx in range(len(blks) - 1):
        assert blks[idx]["end_at"] <= blks[idx + 1]["start_at"]

    # Repeated burnout check / backlog checks do not raise MultipleResultsFound
    b1 = await client.get("/api/v1/simulation/burnout/check", headers=headers)
    b2 = await client.get("/api/v1/simulation/burnout/check", headers=headers)
    assert b1.status_code == 200 and b2.status_code == 200
    async for db_session in app.dependency_overrides[get_db]():
        rows = await db_session.execute(select(TaskBacklog).where(TaskBacklog.task_id == t1.json()["id"]))
        assert len(rows.scalars().all()) == 1
        break


@pytest.mark.asyncio
async def test_calendar_import_only_and_multimodal_validation(client: AsyncClient):
    headers = await _auth_headers(client, "audit_cal@example.com")
    # Create task to ensure export/two-way would see something if allowed
    await client.post("/api/v1/tasks", headers=headers, json={"title": "Export Test", "estimated_duration": 30})

    conn = await client.post(
        "/api/v1/integrations/calendar/connect",
        headers=headers,
        json={"provider": "google_calendar", "account_email": "ro@gmail.com", "sync_mode": "import_only"},
    )
    assert conn.status_code == 200

    sync = await client.post(
        "/api/v1/integrations/calendar/sync",
        headers=headers,
        json={"direction": "export"},
    )
    assert sync.status_code in (200, 400, 403)
    if sync.status_code == 200:
        assert sync.json()["exported_blocks_count"] == 0

    # Commit malformed same start/end time returns 422 instead of 500
    bad_mm = await client.post(
        "/api/v1/integrations/multimodal/commit",
        headers=headers,
        json={
            "items": [
                {
                    "title": "Bad Window",
                    "item_type": "ROUTINE",
                    "day_of_week": None,
                    "start_time": "10:00",
                    "end_time": "10:00",
                    "estimated_duration": 30,
                    "confidence_score": 0.9,
                    "needs_clarification": False,
                }
            ],
            "activate_as_routines": True,
            "create_commitments": False,
        },
    )
    assert bad_mm.status_code == 422


def test_scheduling_edge_cases_equal_priority_blocked_and_cross_midnight():
    # Cross-midnight clock parsing
    mode, s_m, e_m = extract_task_time_intent("Time: 10:00 PM - 01:00 AM")
    assert mode == "fixed"
    assert s_m == 22 * 60
    assert e_m == 25 * 60

    target_d = _next_monday_or_weekday()
    base = datetime.combine(target_d, time.min, tzinfo=timezone.utc)
    slots = [
        FreeSlot(
            slot_index=0,
            target_date=target_d,
            start_at=base + timedelta(hours=9),
            end_at=base + timedelta(hours=13),
            duration_minutes=240,
            is_sunday=False,
            time_of_day="morning",
        )
    ]

    tasks = [
        SchedulingTaskSpec(
            task_id="eq1",
            title="Equal Priority 1",
            duration_minutes=45,
            priority="P2",
            cognitive_load="medium",
            splittable=False,
            min_session_duration=15,
            preferred_window="any",
            deadline=None,
            is_sunday_eligible=False,
        ),
        SchedulingTaskSpec(
            task_id="eq2",
            title="Equal Priority 2",
            duration_minutes=45,
            priority="P2",
            cognitive_load="medium",
            splittable=False,
            min_session_duration=15,
            preferred_window="any",
            deadline=None,
            is_sunday_eligible=False,
        ),
        SchedulingTaskSpec(
            task_id="too_late_deadline",
            title="Already Past Deadline Task",
            duration_minutes=45,
            priority="P1",
            cognitive_load="deep_work",
            splittable=False,
            min_session_duration=15,
            preferred_window="any",
            deadline=base + timedelta(hours=8),  # Before 09:00 earliest slot
            is_sunday_eligible=False,
        ),
    ]

    blocks, unsched, diag = ortools_optimizer.solve(
        tasks=tasks,
        free_slots=slots,
        horizon_start=base,
        config=HardConstraintConfig(transition_buffer_minutes=15, sunday_only_backlog=True),
    )
    placed_ids = {b.reference_id for b in blocks}
    assert placed_ids == {"eq1", "eq2"}
    assert any(u.task_id == "too_late_deadline" for u in unsched)
    # Check equal-priority blocks never overlap and honor 15m transition gap
    sorted_blks = sorted(blocks, key=lambda b: b.start_at)
    assert (sorted_blks[1].start_at - sorted_blks[0].end_at).total_seconds() >= 15 * 60


@pytest.mark.asyncio
async def test_dotted_meridiem_parsing_utc_serialization_and_rejected_confirm_409(client: AsyncClient):
    # Dotted "a.m." / "p.m." clock tokens must parse accurately without 04:30 AM shift or mis-AM/PM
    items = task_understanding_service._deterministic_parse_smart_tasks(
        "Complete project from 10:00 a.m. to 12:00 p.m."
    )
    assert len(items) == 1
    assert items[0].explicit_start_hhmm == "10:00"
    assert items[0].explicit_end_hhmm == "12:00"
    assert items[0].duration_minutes == 120
    assert items[0].time_mode == "fixed"

    mode, s_min, e_min = extract_task_time_intent("Time: 10:00 a.m. - 12:00 p.m.")
    assert mode == "fixed"
    assert (s_min, e_min) == (600, 720)

    headers = await _auth_headers(client, "audit_utc_iso@example.com")
    t_resp = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Complete project",
            "description": "Time: 10:00 a.m. - 12:00 p.m.",
            "estimated_duration": 120,
            "priority": "P2",
        },
    )
    assert t_resp.status_code == 201
    tid = t_resp.json()["id"]

    target_d = _next_monday_or_weekday().isoformat()
    com_resp = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d,
            "blocks": [
                {
                    "task_id": tid,
                    "title": "Complete project",
                    "start_at": f"{target_d}T10:00:00Z",
                    "end_at": f"{target_d}T12:00:00Z",
                }
            ],
        },
    )
    assert com_resp.status_code == 200

    # GET /schedules/current loads from SQLite (which strips tzinfo) - serializer MUST emit explicit UTC offset
    cur_resp = await client.get("/api/v1/schedules/current", headers=headers)
    assert cur_resp.status_code == 200
    blk = next(b for b in cur_resp.json()["blocks"] if b["reference_id"] == tid)
    assert blk["start_at"].startswith(f"{target_d}T10:00:00")
    assert blk["start_at"].endswith(("Z", "+00:00"))
    assert blk["end_at"].startswith(f"{target_d}T12:00:00")
    assert blk["end_at"].endswith(("Z", "+00:00"))

    # Rejected schedule cannot be confirmed (returns 409)
    opt = await client.post(
        "/api/v1/schedules/optimize",
        headers=headers,
        json={"start_date": target_d, "end_date": target_d},
    )
    assert opt.status_code == 200
    prop_id = opt.json()["schedule_id"]
    rej = await client.post(f"/api/v1/schedules/{prop_id}/reject", headers=headers)
    assert rej.status_code == 200
    conf_rej = await client.post(f"/api/v1/schedules/{prop_id}/confirm", headers=headers)
    assert conf_rej.status_code == 409
