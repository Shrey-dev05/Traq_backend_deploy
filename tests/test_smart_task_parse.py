from datetime import date
import pytest
from httpx import AsyncClient


async def _auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123", "timezone": "Asia/Kolkata"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_parse_smart_task_with_explicit_time_range_registers_and_schedules(client: AsyncClient):
    headers = await _auth_headers(client, "smart_voice_single@example.com")
    today_str = date.today().isoformat()

    resp = await client.post(
        "/api/v1/ai/parse-smart-tasks",
        headers=headers,
        json={
            "text": "i want to complete my maths assigment from 1pm to 3pm",
            "target_date": today_str,
            "auto_create": True,
            "auto_schedule_explicit": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["created_count"] == 1
    assert data["scheduled_count"] == 1
    item = data["items"][0]
    assert "math" in item["title"].lower()
    assert item["duration_minutes"] == 120
    assert item["explicit_start_hhmm"] == "13:00"
    assert item["explicit_end_hhmm"] == "15:00"
    assert item["explicit_time_12h"] == "01:00 PM - 03:00 PM"
    assert item["scheduled_today"] is True

    cur_sched = (await client.get("/api/v1/schedules/current", headers=headers)).json()
    assert cur_sched is not None
    assert cur_sched["status"] == "confirmed"
    blocks = [b for b in cur_sched["blocks"] if b["block_type"] == "TASK_SESSION"]
    assert len(blocks) == 1
    assert blocks[0]["start_at"].startswith(f"{today_str}T13:00")
    assert blocks[0]["end_at"].startswith(f"{today_str}T15:00")


@pytest.mark.asyncio
async def test_parse_smart_tasks_multiple_from_long_description(client: AsyncClient):
    headers = await _auth_headers(client, "smart_voice_multi@example.com")
    today_str = date.today().isoformat()

    resp = await client.post(
        "/api/v1/ai/parse-smart-tasks",
        headers=headers,
        json={
            "text": (
                "I want to complete my maths assignment from 1pm to 3pm and then "
                "revise physics notes from 4pm to 5pm and practice coding for 45 minutes"
            ),
            "target_date": today_str,
            "auto_create": True,
            "auto_schedule_explicit": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["created_count"] >= 2
    assert data["scheduled_count"] >= 2

    all_tasks = (await client.get("/api/v1/tasks", headers=headers)).json()
    assert len(all_tasks) == data["created_count"]

    cur_sched = (await client.get("/api/v1/schedules/current", headers=headers)).json()
    assert cur_sched is not None
    assert len([b for b in cur_sched["blocks"] if b["block_type"] == "TASK_SESSION"]) >= 2
