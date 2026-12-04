import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_standard_routine_extraction(client: AsyncClient):
    # Register & Login user
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "routine_user@example.com",
        "password": "Password123!",
        "full_name": "Routine Tester",
        "timezone": "America/New_York"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    prompt = (
        "I wake up around 7:00 AM, have breakfast until 8:00 AM. "
        "I work from 9:00 AM to 5:00 PM on weekdays with lunch at 1:00 PM. "
        "I go to the gym on Mondays, Wednesdays, and Fridays at 6:00 PM for an hour, "
        "and I like to sleep by 11:00 PM."
    )

    response = await client.post(
        "/api/v1/routines/extract-from-text",
        headers=headers,
        json={"text": prompt, "timezone": "America/New_York"}
    )
    assert response.status_code == 200
    data = response.json()

    assert data["transcript"] == prompt
    assert data["requires_user_confirmation"] is True
    assert len(data["extracted_items"]) >= 5

    names = [item["name"] for item in data["extracted_items"]]
    assert any("Wake" in n for n in names)
    assert any("Work" in n for n in names)
    assert any("Lunch" in n for n in names)
    assert any("Gym" in n for n in names)
    assert any("Sleep" in n for n in names)

    # Verify distinctions: Work/Sleep are FIXED, Gym is FLEXIBLE
    work_item = next(i for i in data["extracted_items"] if "Work" in i["name"])
    assert work_item["routine_type"] == "FIXED"
    assert work_item["is_protected"] is True
    assert work_item["days_of_week"] == [1, 2, 3, 4, 5]  # Mon-Fri weekdays

    gym_item = next(i for i in data["extracted_items"] if "Gym" in i["name"])
    assert gym_item["routine_type"] == "FLEXIBLE"
    assert gym_item["is_protected"] is False  # Flexible per blueprint
    assert set(gym_item["days_of_week"]) == {1, 3, 5}  # Mon, Wed, Fri

@pytest.mark.asyncio
async def test_ambiguous_routine_statement(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "ambiguous_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    prompt = "Sometimes I work late, maybe until 9 PM, but it depends on the day."
    response = await client.post(
        "/api/v1/routines/extract-from-text",
        headers=headers,
        json={"text": prompt}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["uncertainty_detected"] is True
    assert len(data["follow_up_questions"]) > 0

@pytest.mark.asyncio
async def test_incomplete_routine_statement(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "incomplete_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Only mentions work, leaves sleep and wake missing
    prompt = "I work from 9:00 AM to 5:00 PM."
    response = await client.post(
        "/api/v1/routines/extract-from-text",
        headers=headers,
        json={"text": prompt}
    )
    assert response.status_code == 200
    data = response.json()
    follow_ups = " ".join(data["follow_up_questions"]).lower()
    assert "sleep" in follow_ups
    assert "wake" in follow_ups

@pytest.mark.asyncio
async def test_approximate_and_commute_handling(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "commute_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    prompt = "I usually wake up around 7:00 AM and commute at 8:15 AM for 45 mins. Sleep at 11 PM."
    response = await client.post(
        "/api/v1/routines/extract-from-text",
        headers=headers,
        json={"text": prompt}
    )
    assert response.status_code == 200
    data = response.json()
    wake_item = next(i for i in data["extracted_items"] if "Wake" in i["name"])
    assert wake_item["routine_type"] == "APPROXIMATE"
    assert wake_item["confidence"] < 1.0

    commute_item = next(i for i in data["extracted_items"] if "Commute" in i["name"])
    assert commute_item["duration_minutes"] == 45

@pytest.mark.asyncio
async def test_batch_activation_and_user_scoping(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={
        "email": "batch_user_a@example.com",
        "password": "Password123!"
    })
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    items_to_activate = [
        {
            "name": "Morning Work",
            "start_time": "09:00",
            "end_time": "12:00",
            "flexibility": "FIXED",
            "is_protected": True,
            "day_of_week": 1
        },
        {
            "name": "Afternoon Work",
            "start_time": "13:00",
            "end_time": "17:00",
            "flexibility": "FIXED",
            "is_protected": True,
            "day_of_week": 1
        }
    ]

    activate_resp = await client.post(
        "/api/v1/routines/batch-activate",
        headers=headers_a,
        json={"items": items_to_activate, "replace_existing": True}
    )
    assert activate_resp.status_code == 201
    activated = activate_resp.json()
    assert len(activated) == 2
    item_id = activated[0]["id"]

    # List routines for User A
    list_resp = await client.get("/api/v1/routines", headers=headers_a)
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 2

    # User B should NOT see User A's routines
    signup_b = await client.post("/api/v1/auth/signup", json={
        "email": "batch_user_b@example.com",
        "password": "Password123!"
    })
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    list_b = await client.get("/api/v1/routines", headers=headers_b)
    assert list_b.status_code == 200
    assert len(list_b.json()) == 0

    # User B cannot delete User A's routine item
    del_b = await client.delete(f"/api/v1/routines/{item_id}", headers=headers_b)
    assert del_b.status_code == 404

    # User A can delete their routine item
    del_a = await client.delete(f"/api/v1/routines/{item_id}", headers=headers_a)
    assert del_a.status_code == 204
