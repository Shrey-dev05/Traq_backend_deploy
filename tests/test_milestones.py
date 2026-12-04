import pytest
from httpx import AsyncClient


async def _auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123", "timezone": "Asia/Kolkata"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_milestones_crud_across_all_horizons(client: AsyncClient):
    headers = await _auth_headers(client, "milestones_user@example.com")

    horizons = [
        ("week", "Complete OS assignment", "study"),
        ("month", "Finish full DSA sheet", "study"),
        ("three_months", "Launch portfolio web app", "work"),
        ("six_months", "Run a half marathon", "health"),
        ("year", "Master backend distributed systems", "work"),
    ]

    created_ids = {}
    for horizon, title, cat in horizons:
        resp = await client.post(
            "/api/v1/milestones",
            headers=headers,
            json={
                "title": title,
                "description": f"Goal for {horizon}",
                "horizon": horizon,
                "category": cat,
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["title"] == title
        assert data["horizon"] == horizon
        assert data["category"] == cat
        assert data["is_completed"] is False
        assert data["target_date"] is not None
        created_ids[horizon] = data["id"]

    # List all
    all_resp = await client.get("/api/v1/milestones", headers=headers)
    assert all_resp.status_code == 200
    assert len(all_resp.json()) == 5

    # Filter by horizon
    q_resp = await client.get("/api/v1/milestones?horizon=three_months", headers=headers)
    assert q_resp.status_code == 200
    q_list = q_resp.json()
    assert len(q_list) == 1
    assert q_list[0]["title"] == "Launch portfolio web app"

    # Toggle completion & edit title/horizon
    week_id = created_ids["week"]
    upd_resp = await client.put(
        f"/api/v1/milestones/{week_id}",
        headers=headers,
        json={"title": "Submit OS assignment", "is_completed": True},
    )
    assert upd_resp.status_code == 200
    upd_data = upd_resp.json()
    assert upd_data["title"] == "Submit OS assignment"
    assert upd_data["is_completed"] is True
    assert upd_data["completed_at"] is not None

    # Delete
    del_resp = await client.delete(f"/api/v1/milestones/{created_ids['year']}", headers=headers)
    assert del_resp.status_code == 204

    after_del = await client.get("/api/v1/milestones", headers=headers)
    assert len(after_del.json()) == 4
