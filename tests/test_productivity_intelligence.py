import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_productivity_profile_initialization_and_update(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "prod_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Fetch initial profile
    res = await client.get("/api/v1/productivity/profile", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["chronotype"] == "morning_lark"
    assert data["energy_peak_start"] == "08:30"
    assert data["deep_work_bias_ratio"] == 1.2
    assert "accuracy_summary" in data

    # 2. Update to Night Owl
    upd_res = await client.put(
        "/api/v1/productivity/profile",
        headers=headers,
        json={"chronotype": "night_owl"}
    )
    assert upd_res.status_code == 200
    upd_data = upd_res.json()
    assert upd_data["chronotype"] == "night_owl"
    assert upd_data["energy_peak_start"] == "17:00"
    assert upd_data["energy_peak_end"] == "21:00"

@pytest.mark.asyncio
async def test_duration_calibration_on_task_estimation(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "prod_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create Deep Work task
    task_res = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Complex Algorithm Implementation",
        "estimated_duration": 60,
        "cognitive_load": "deep_work",
        "priority": "P1"
    })
    task_id = task_res.json()["id"]

    # Request task calibration
    cal_res = await client.get(f"/api/v1/productivity/calibrate-task/{task_id}", headers=headers)
    assert cal_res.status_code == 200
    cal_data = cal_res.json()
    assert cal_data["task_id"] == task_id
    assert cal_data["original_estimated_duration"] == 60
    # 60 * 1.2 = 72 -> rounded to nearest 15m is 75m
    assert cal_data["calibrated_duration"] == 75
    assert cal_data["applied_bias_ratio"] == 1.2
    assert "Peak Focus Hours" in cal_data["recommended_window"]

@pytest.mark.asyncio
async def test_postponement_diagnostics_and_decomposition_remedy(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "prod_user3@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create oversized task (120 mins)
    task_res = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Comprehensive Architecture Documentation",
        "estimated_duration": 120,
        "cognitive_load": "deep_work",
        "priority": "P2"
    })
    task_id = task_res.json()["id"]

    # Simulate rollover into TaskBacklog via Saturday review / overflow
    # Or simulate partial progress causing carryover
    await client.post(f"/api/v1/tasks/{task_id}/session/log", headers=headers, json={
        "allocated_duration_minutes": 30,
        "actual_duration_minutes": 30,
        "outcome": "PARTIAL",
        "remaining_effort_minutes": 120,
        "notes": "Postponed remainder"
    })

    # Get postponement diagnostics
    diag_res = await client.get("/api/v1/productivity/postponement-diagnostics", headers=headers)
    assert diag_res.status_code == 200
    diags = diag_res.json()
    assert len(diags) >= 1
    target = next((d for d in diags if d["task_id"] == task_id), None)
    assert target is not None
    assert target["primary_friction_factor"] == "OVERSIZED_TASK"
    assert "DECOMPOSE_30M" in target["available_remedies"]

    # Apply decomposition remedy
    rem_res = await client.post(
        "/api/v1/productivity/postponement-remedy",
        headers=headers,
        json={"task_id": task_id, "remedy_type": "DECOMPOSE_30M"}
    )
    assert rem_res.status_code == 200
    rem_data = rem_res.json()
    assert rem_data["status"] == "applied"
    assert len(rem_data["subtask_ids"]) == 4 # 120m / 30m = 4 parts

@pytest.mark.asyncio
async def test_cross_user_isolation_on_productivity(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={"email": "prod_a@example.com", "password": "Password123!"})
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    signup_b = await client.post("/api/v1/auth/signup", json={"email": "prod_b@example.com", "password": "Password123!"})
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    task_a = await client.post("/api/v1/tasks", headers=headers_a, json={
        "title": "Private User A Project",
        "estimated_duration": 45
    })
    task_id_a = task_a.json()["id"]

    # User B cannot calibrate User A's task
    cal_unauth = await client.get(f"/api/v1/productivity/calibrate-task/{task_id_a}", headers=headers_b)
    assert cal_unauth.status_code == 404

    # User B cannot apply remedy to User A's task
    rem_unauth = await client.post(
        "/api/v1/productivity/postponement-remedy",
        headers=headers_b,
        json={"task_id": task_id_a, "remedy_type": "DOWNGRADE_PRIORITY"}
    )
    assert rem_unauth.status_code == 400
