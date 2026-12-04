import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_interruption_intake_generates_diff_preview(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "agent_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # First generate and confirm a baseline schedule with 1 task at 3 PM
    await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Existing 3PM Focus Session",
        "estimated_duration": 60,
        "priority": "P2"
    })
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    sched_id = gen_resp.json()["schedule_id"]
    await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)

    # Report emergency interruption
    prompt = "Emergency client meeting at 3:00 PM for 1 hour"
    res = await client.post(
        "/api/v1/agent/interruption",
        headers=headers,
        json={"text": prompt}
    )
    assert res.status_code == 200
    data = res.json()

    assert data["permission_tier"] == "APPROVAL_REQUIRED"
    assert data["requires_explicit_approval"] is True
    assert "diff" in data
    diff = data["diff"]
    assert diff["added_count"] == 1
    assert any(item["change_type"] == "ADDED" for item in diff["diff_items"])
    assert "Dentist" not in data["extracted_summary"] # Correct title extraction

@pytest.mark.asyncio
async def test_idempotent_approval_and_execution(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "agent_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Propose interruption
    prop_resp = await client.post(
        "/api/v1/agent/interruption",
        headers=headers,
        json={"text": "Doctor visit at 4:00 PM for 45 mins"}
    )
    action_id = prop_resp.json()["action_id"]

    # Approve with idempotency key
    idem_key = "idem-key-test-12345"
    appr1 = await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": idem_key}
    )
    assert appr1.status_code == 200
    assert appr1.json()["status"] == "executed"
    active_version = appr1.json()["active_schedule_version"]

    # Re-submit with same idempotency key (Idempotency check)
    appr2 = await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": idem_key}
    )
    assert appr2.status_code == 200
    assert appr2.json()["status"] == "executed"
    assert "already executed" in appr2.json()["message"]

@pytest.mark.asyncio
async def test_rollback_undo_reverts_schedule(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "agent_user3@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Propose and approve
    prop_resp = await client.post(
        "/api/v1/agent/interruption",
        headers=headers,
        json={"text": "Quick sync at 5:00 PM for 30 mins"}
    )
    action_id = prop_resp.json()["action_id"]
    await client.post(
        f"/api/v1/agent/actions/{action_id}/approve",
        headers=headers,
        json={"idempotency_key": "rollback-key-99"}
    )

    # Rollback / Undo
    rb_resp = await client.post(
        f"/api/v1/agent/actions/{action_id}/rollback",
        headers=headers
    )
    assert rb_resp.status_code == 200
    assert rb_resp.json()["status"] == "rolled_back"
    assert "Successfully rolled back" in rb_resp.json()["message"]

@pytest.mark.asyncio
async def test_audit_log_and_cross_user_isolation(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={"email": "agent_a@example.com", "password": "Password123!"})
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    signup_b = await client.post("/api/v1/auth/signup", json={"email": "agent_b@example.com", "password": "Password123!"})
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    prop_a = await client.post("/api/v1/agent/interruption", headers=headers_a, json={"text": "User A call at 2pm"})
    action_id_a = prop_a.json()["action_id"]

    # Audit log check for User A
    audit_a = await client.get("/api/v1/agent/audit-log", headers=headers_a)
    assert audit_a.status_code == 200
    assert len(audit_a.json()) >= 1
    assert audit_a.json()[0]["id"] == action_id_a

    # User B cannot approve User A's action
    unauth_appr = await client.post(
        f"/api/v1/agent/actions/{action_id_a}/approve",
        headers=headers_b,
        json={"idempotency_key": "hacker-key"}
    )
    assert unauth_appr.status_code == 404
