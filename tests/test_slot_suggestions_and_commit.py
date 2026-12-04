from datetime import date, timedelta
import pytest
from httpx import AsyncClient


async def _auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123", "timezone": "Asia/Kolkata"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_suggest_slots_multiple_tasks_and_commit_to_today(client: AsyncClient):
    headers = await _auth_headers(client, "slot_suggester_user@example.com")

    # Add fixed daily routines leaving 10:00 AM - 05:00 PM open
    routines_resp = await client.post(
        "/api/v1/routines/batch-activate",
        headers=headers,
        json={
            "replace_existing": True,
            "items": [
                {
                    "name": "Morning Workout",
                    "category": "fitness",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "06:00",
                    "end_time": "08:00",
                    "is_protected": True,
                },
                {
                    "name": "Meal Prep",
                    "category": "personal",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "08:00",
                    "end_time": "10:00",
                    "is_protected": True,
                },
                {
                    "name": "Evening Exercise",
                    "category": "fitness",
                    "routine_type": "FIXED",
                    "flexibility": "FIXED",
                    "day_of_week": None,
                    "start_time": "17:00",
                    "end_time": "18:00",
                    "is_protected": True,
                },
            ],
        },
    )
    assert routines_resp.status_code == 201

    # Create two tasks: 2-hour assignment (P1) and 45-min review (P2)
    t1 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Completing my assignment",
            "category": "study",
            "priority": "P1",
            "cognitive_load": "deep_work",
            "estimated_duration": 120,
            "preferred_window": "afternoon",
        },
    )
    assert t1.status_code in (200, 201)
    task1 = t1.json()

    t2 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Review class notes",
            "category": "study",
            "priority": "P2",
            "cognitive_load": "medium",
            "estimated_duration": 45,
            "preferred_window": "afternoon",
        },
    )
    assert t2.status_code in (200, 201)
    task2 = t2.json()

    # Use a weekday (Monday..Saturday) so Sunday catch-up policy doesn't block normal tasks
    today_d = date.today()
    target_d = today_d + timedelta(days=1) if today_d.weekday() == 6 else today_d

    # Ask AI/slot engine at 11:45 -> first 15m boundary is 12:00 PM, so 2h assignment fits 12:00 PM - 02:00 PM
    sug_resp = await client.post(
        "/api/v1/ai/suggest-task-slots",
        headers=headers,
        json={
            "target_date": target_d.isoformat(),
            "current_time_hhmm": "11:45",
        },
    )
    assert sug_resp.status_code == 200
    data = sug_resp.json()
    assert len(data["suggestions"]) == 2

    by_id = {s["task_id"]: s for s in data["suggestions"]}
    assert task1["id"] in by_id
    assert task2["id"] in by_id

    s1 = by_id[task1["id"]]
    assert s1["start_time_12h"] == "12:00 PM"
    assert s1["end_time_12h"] == "02:00 PM"
    assert "12:00 PM" in s1["suggestion_text"]
    assert "02:00 PM" in s1["suggestion_text"]
    assert "2 hours" in s1["suggestion_text"]

    # Commit the first suggested task directly -> must immediately appear in /schedules/current
    commit1 = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d.isoformat(),
            "blocks": [
                {
                    "task_id": s1["task_id"],
                    "title": s1["task_title"],
                    "start_at": s1["start_at_iso"],
                    "end_at": s1["end_at_iso"],
                }
            ],
        },
    )
    assert commit1.status_code == 200
    assert commit1.json()["status"] == "confirmed"

    # Commit the second suggested task -> should keep task1 intact AND add task2!
    s2 = by_id[task2["id"]]
    commit2 = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d.isoformat(),
            "blocks": [
                {
                    "task_id": s2["task_id"],
                    "title": s2["task_title"],
                    "start_at": s2["start_at_iso"],
                    "end_at": s2["end_at_iso"],
                }
            ],
        },
    )
    assert commit2.status_code == 200

    current_resp = await client.get("/api/v1/schedules/current", headers=headers)
    assert current_resp.status_code == 200
    current = current_resp.json()
    assert current["status"] == "confirmed"
    titles = {b["title"] for b in current["blocks"] if b["block_type"] == "TASK_SESSION"}
    assert "Completing my assignment" in titles
    assert "Review class notes" in titles

    tasks_after = (await client.get("/api/v1/tasks", headers=headers)).json()
    statuses = {t["id"]: t["status"] for t in tasks_after}
    assert statuses[task1["id"]] == "scheduled"
    assert statuses[task2["id"]] == "scheduled"
