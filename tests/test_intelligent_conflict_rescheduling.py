from datetime import date, datetime, timedelta, timezone
import pytest
from httpx import AsyncClient


async def _auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123", "timezone": "Asia/Kolkata"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


async def _setup_routines(client: AsyncClient, headers: dict) -> None:
    resp = await client.post(
        "/api/v1/routines/batch-activate",
        headers=headers,
        json={
            "replace_existing": True,
            "items": [
                {
                    "name": "Morning Sleep Guard",
                    "category": "personal",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "07:00",
                    "end_time": "09:00",
                    "is_protected": True,
                },
                {
                    "name": "Lunch Break",
                    "category": "personal",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "13:00",
                    "end_time": "14:00",
                    "is_protected": True,
                },
            ],
        },
    )
    assert resp.status_code == 201


@pytest.mark.asyncio
async def test_conflict_smart_check_asks_and_preserves_then_reschedules_displaced_task(client: AsyncClient):
    headers = await _auth_headers(client, "conflict_smart_check@example.com")
    await _setup_routines(client, headers)

    today_d = date.today()
    target_d = today_d + timedelta(days=1) if today_d.weekday() == 6 else today_d
    d_str = target_d.isoformat()

    # 1. Create Task A (2 PM - 4 PM) and Task B (new urgent commitment 2 PM - 4 PM)
    t_a = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Maths Assignment",
                "category": "study",
                "priority": "P2",
                "cognitive_load": "deep_work",
                "estimated_duration": 120,
                "preferred_window": "afternoon",
            },
        )
    ).json()

    t_b = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Urgent Client Commitment",
                "category": "work",
                "priority": "P1",
                "cognitive_load": "deep_work",
                "estimated_duration": 120,
                "preferred_window": "afternoon",
            },
        )
    ).json()

    # Commit Task A into 2:00 PM - 4:00 PM
    c1 = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "blocks": [
                {
                    "task_id": t_a["id"],
                    "title": t_a["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )
    assert c1.status_code == 200
    assert c1.json()["committed"] is True

    # 2. Try to schedule Task B into 2:00 PM - 4:00 PM with smart_check (default APPROVAL_REQUIRED)
    c_check = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "conflict_strategy": "smart_check",
            "current_time_hhmm": "09:00",
            "blocks": [
                {
                    "task_id": t_b["id"],
                    "title": t_b["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )
    assert c_check.status_code == 200
    check_data = c_check.json()
    assert check_data["committed"] is False
    assert check_data["requires_user_choice"] is True
    cr = check_data["conflict_resolution"]
    assert cr["has_conflicts"] is True
    assert len(cr["displaced_tasks"]) == 1

    dp = cr["displaced_tasks"][0]
    assert dp["task_id"] == t_a["id"]
    assert dp["task_title"] == "Maths Assignment"
    assert dp["overlapping_with_title"] == "Urgent Client Commitment"
    assert dp["recommended_slot"] is not None
    assert len(dp["alternative_slots"]) >= 1
    # Verify recommended alternative does NOT overlap 14:00-16:00 on target_d
    rec = dp["recommended_slot"]
    assert not (
        rec["target_date"] == d_str
        and rec["start_at"] < f"{d_str}T16:00:00Z"
        and rec["end_at"] > f"{d_str}T14:00:00Z"
    )

    # Existing schedule must still be untouched while waiting for user choice
    cur_before = (await client.get("/api/v1/schedules/current", headers=headers)).json()
    cur_titles = [b["title"] for b in cur_before["blocks"] if b["block_type"] == "TASK_SESSION"]
    assert cur_titles == ["Maths Assignment"]

    # 3. User approves moving Task A to the recommended slot while putting Task B at 2:00 PM - 4:00 PM
    c_apply = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "conflict_strategy": "auto_reschedule",
            "current_time_hhmm": "09:00",
            "blocks": [
                {
                    "task_id": t_b["id"],
                    "title": t_b["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
            "reschedule_overrides": {
                t_a["id"]: {
                    "start_at": rec["start_at"],
                    "end_at": rec["end_at"],
                }
            },
        },
    )
    assert c_apply.status_code == 200
    applied = c_apply.json()
    assert applied["committed"] is True
    assert applied["requires_user_choice"] is False

    task_blocks = [b for b in applied["blocks"] if b["block_type"] == "TASK_SESSION"]
    assert len(task_blocks) == 2
    by_task = {b["reference_id"]: b for b in task_blocks}
    assert t_b["id"] in by_task and t_a["id"] in by_task
    assert by_task[t_b["id"]]["start_at"].startswith(f"{d_str}T14:00")
    assert by_task[t_a["id"]]["start_at"] == rec["start_at"].replace("+00:00", "Z") or by_task[t_a["id"]]["start_at"][:16] == rec["start_at"][:16]


@pytest.mark.asyncio
async def test_autonomous_conflict_automatically_reschedules_lower_priority_task(client: AsyncClient):
    headers = await _auth_headers(client, "conflict_autonomous@example.com")
    await _setup_routines(client, headers)

    # Set user preference to AUTONOMOUS and configure single morning focus window so best slot is unambiguous
    pref_resp = await client.put(
        "/api/v1/auth/preferences",
        headers=headers,
        json={"autonomy_tier": "AUTONOMOUS", "max_daily_focus_minutes": 480},
    )
    assert pref_resp.status_code == 200

    today_d = date.today()
    target_d = today_d + timedelta(days=1) if today_d.weekday() == 6 else today_d
    d_str = target_d.isoformat()

    t_low = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Organize Desk Notes",
                "category": "chore",
                "priority": "P4",
                "cognitive_load": "light",
                "estimated_duration": 60,
                "preferred_window": "evening",
            },
        )
    ).json()

    t_high = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Critical Architecture Review",
                "category": "work",
                "priority": "P1",
                "cognitive_load": "deep_work",
                "estimated_duration": 120,
                "preferred_window": "afternoon",
            },
        )
    ).json()

    await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "blocks": [
                {
                    "task_id": t_low["id"],
                    "title": t_low["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T15:00:00Z",
                }
            ],
        },
    )

    # auto_reschedule moves displaced P4 task without losing it
    res = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "conflict_strategy": "auto_reschedule",
            "current_time_hhmm": "09:00",
            "blocks": [
                {
                    "task_id": t_high["id"],
                    "title": t_high["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["committed"] is True
    task_blocks = [b for b in data["blocks"] if b["block_type"] == "TASK_SESSION"]
    assert len(task_blocks) == 2
    assert len(data["conflict_resolution"]["rescheduled_blocks"]) == 1
    moved = data["conflict_resolution"]["rescheduled_blocks"][0]
    assert moved["reference_id"] == t_low["id"]
    # Verify moved block doesn't overlap 14:00-16:00
    assert not (moved["start_at"] < f"{d_str}T16:00:00Z" and moved["end_at"] > f"{d_str}T14:00:00Z")


@pytest.mark.asyncio
async def test_no_available_slot_preserves_displaced_task_in_inbox_never_deletes(client: AsyncClient):
    headers = await _auth_headers(client, "conflict_no_slot@example.com")

    # Block entire day except 2:00 PM - 4:00 PM across all days so no alternative 2h slot fits
    r = await client.post(
        "/api/v1/routines/batch-activate",
        headers=headers,
        json={
            "replace_existing": True,
            "items": [
                {
                    "name": "Morning Block",
                    "category": "work_study",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "07:00",
                    "end_time": "14:00",
                    "is_protected": True,
                },
                {
                    "name": "Evening Block",
                    "category": "work_study",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "16:00",
                    "end_time": "23:00",
                    "is_protected": True,
                },
            ],
        },
    )
    assert r.status_code == 201

    today_d = date.today()
    target_d = today_d + timedelta(days=1) if today_d.weekday() == 6 else today_d
    d_str = target_d.isoformat()

    t1 = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Deep Study",
                "category": "study",
                "priority": "P2",
                "cognitive_load": "deep_work",
                "estimated_duration": 120,
            },
        )
    ).json()
    t2 = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Emergency Call",
                "category": "work",
                "priority": "P1",
                "cognitive_load": "deep_work",
                "estimated_duration": 120,
            },
        )
    ).json()

    await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "blocks": [
                {
                    "task_id": t1["id"],
                    "title": t1["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )

    # Smart check must ask user because no open slot exists
    check = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "conflict_strategy": "smart_check",
            "blocks": [
                {
                    "task_id": t2["id"],
                    "title": t2["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )
    assert check.status_code == 200
    cdata = check.json()
    assert cdata["requires_user_choice"] is True
    assert cdata["conflict_resolution"]["displaced_tasks"][0]["confidence"] == "none"

    # Even with auto_reschedule when zero slots fit, t1 is returned cleanly to inbox (never deleted!)
    res = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": d_str,
            "conflict_strategy": "auto_reschedule",
            "blocks": [
                {
                    "task_id": t2["id"],
                    "title": t2["title"],
                    "start_at": f"{d_str}T14:00:00Z",
                    "end_at": f"{d_str}T16:00:00Z",
                }
            ],
        },
    )
    assert res.status_code == 200
    rdata = res.json()
    assert rdata["unscheduled_task_count"] == 1
    assert rdata["unscheduled_tasks"][0]["task_id"] == t1["id"]

    tasks_all = (await client.get("/api/v1/tasks", headers=headers)).json()
    by_id = {t["id"]: t for t in tasks_all}
    assert t1["id"] in by_id
    assert by_id[t1["id"]]["title"] == "Deep Study"
    assert by_id[t1["id"]]["status"] == "inbox"
    assert by_id[t2["id"]]["status"] == "scheduled"
