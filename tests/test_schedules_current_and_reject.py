from datetime import date, datetime, timezone
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.models.schedule import Schedule, ScheduleBlock
from app.models.user import User
from conftest import TestAsyncSessionLocal


async def _auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_get_current_schedule_and_reject_proposal(client: AsyncClient):
    headers = await _auth_headers(client, "sched_current@example.com")

    empty_resp = await client.get("/api/v1/schedules/current", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json() is None

    async with TestAsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.email == "sched_current@example.com"))).scalar_one()
        confirmed = Schedule(
            user_id=user.id,
            version_number=1,
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 1),
            status="confirmed",
            confidence_score=0.92,
        )
        db.add(confirmed)
        await db.flush()
        db.add(
            ScheduleBlock(
                schedule_id=confirmed.id,
                block_type="TASK_SESSION",
                title="Confirmed Real Session",
                start_at=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
                end_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
                is_locked=False,
            )
        )
        proposed = Schedule(
            user_id=user.id,
            version_number=2,
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 1),
            status="proposed",
            confidence_score=0.85,
        )
        db.add(proposed)
        await db.commit()
        proposed_id = proposed.id

    current = await client.get("/api/v1/schedules/current", headers=headers)
    assert current.status_code == 200
    data = current.json()
    assert data["status"] == "confirmed"
    assert len(data["blocks"]) == 1
    assert data["blocks"][0]["title"] == "Confirmed Real Session"
    assert data["blocks"][0]["duration_minutes"] == 60

    reject = await client.post(f"/api/v1/schedules/{proposed_id}/reject", headers=headers)
    assert reject.status_code == 200
    assert reject.json()["status"] == "rejected"

    still_current = await client.get("/api/v1/schedules/current", headers=headers)
    assert still_current.status_code == 200
    assert still_current.json()["status"] == "confirmed"
