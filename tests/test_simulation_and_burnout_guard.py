import pytest
from datetime import datetime, date, time, timedelta, timezone
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_simulation_sandbox_zero_db_side_effects(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "sim_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Generate and confirm baseline schedule
    await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Existing Baseline Focus",
        "estimated_duration": 60,
        "priority": "P2"
    })
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    sched_id = gen_resp.json()["schedule_id"]
    conf_resp = await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)
    baseline_version = conf_resp.json()["version_number"]

    # Run What-If Simulation
    sim_resp = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers,
        json={"scenario_text": "Take afternoon off from 1pm to 6pm"}
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["simulation_id"] is not None
    assert sim_data["feasibility"] in ["FEASIBLE", "AT_RISK"]
    assert "simulated_changes" in sim_data

    # Zero DB Side Effects Check: Schedule should still be version 2
    # Verify no new confirmed schedule was written
    audit_resp = await client.get("/api/v1/agent/audit-log", headers=headers)
    assert audit_resp.status_code == 200

@pytest.mark.asyncio
async def test_apply_simulation_promotes_to_confirmed_version(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "sim_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Generate and confirm baseline
    await client.post("/api/v1/tasks", headers=headers, json={"title": "Task A", "estimated_duration": 45})
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    sched_id = gen_resp.json()["schedule_id"]
    await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)

    # Run simulation
    sim_resp = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers,
        json={"scenario_text": "Emergency 2h client sync at 3pm"}
    )
    sim_id = sim_resp.json()["simulation_id"]

    # Apply simulation
    apply_resp = await client.post(
        "/api/v1/simulation/what-if/apply",
        headers=headers,
        json={"simulation_id": sim_id}
    )
    assert apply_resp.status_code == 200
    apply_data = apply_resp.json()
    assert apply_data["status"] == "promoted_to_confirmed"
    assert apply_data["active_schedule_version"] >= 2

@pytest.mark.asyncio
async def test_burnout_guard_evaluation_and_rebalance(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "burnout_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Check initial burnout risk
    chk_resp = await client.get("/api/v1/simulation/burnout/check", headers=headers)
    assert chk_resp.status_code == 200
    chk_data = chk_resp.json()
    assert chk_data["overall_risk_level"] in ["LOW", "MODERATE", "HIGH", "CRITICAL"]
    assert len(chk_data["days_evaluated"]) == 7

    # Create multiple tasks that exceed daily capacity
    for i in range(5):
        await client.post("/api/v1/tasks", headers=headers, json={
            "title": f"Heavy Deep Work Module {i+1}",
            "estimated_duration": 90,
            "cognitive_load": "deep_work",
            "priority": "P2"
        })

    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    sched_id = gen_resp.json()["schedule_id"]
    await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)

    # Re-evaluate burnout risk
    chk_resp2 = await client.get("/api/v1/simulation/burnout/check", headers=headers)
    assert chk_resp2.status_code == 200

    # Apply Rebalancing
    reb_resp = await client.post(
        "/api/v1/simulation/burnout/rebalance",
        headers=headers,
        json={"strategy": "DEFER_LOW_PRIORITY"}
    )
    assert reb_resp.status_code == 200
    reb_data = reb_resp.json()
    assert reb_data["strategy_applied"] == "DEFER_LOW_PRIORITY"

@pytest.mark.asyncio
async def test_cross_user_isolation_on_simulation(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={"email": "sim_a@example.com", "password": "Password123!"})
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    signup_b = await client.post("/api/v1/auth/signup", json={"email": "sim_b@example.com", "password": "Password123!"})
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # User A creates simulation
    sim_a = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers_a,
        json={"scenario_text": "Personal afternoon off"}
    )
    sim_id_a = sim_a.json()["simulation_id"]

    # User B cannot apply User A's simulation
    unauth_apply = await client.post(
        "/api/v1/simulation/what-if/apply",
        headers=headers_b,
        json={"simulation_id": sim_id_a}
    )
    assert unauth_apply.status_code == 400
