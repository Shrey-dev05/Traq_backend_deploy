import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_partial_completion_preserves_task_identity_and_allocates_buffer(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "lifecycle_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Create a 60m task
    t_resp = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Write Technical Blog Post",
        "estimated_duration": 60,
        "priority": "P2"
    })
    task_id = t_resp.json()["id"]

    # 2. Mark Partially Completed (30 mins remaining)
    progress_resp = await client.post(
        f"/api/v1/tasks/{task_id}/progress",
        headers=headers,
        json={
            "completion_state": "PARTIALLY_COMPLETED",
            "remaining_duration_minutes": 30,
            "session_notes": "Finished initial draft, need revision"
        }
    )
    assert progress_resp.status_code == 200
    p_data = progress_resp.json()

    # PHASE GATE VERIFICATION:
    # Task ID MUST BE PRESERVED
    assert p_data["task_id"] == task_id
    assert p_data["remaining_effort"] == 30
    assert p_data["status"] == "partially_completed"
    assert p_data["destination"] == "DAILY_BUFFER"
    assert p_data["allocated_buffer_minutes"] == 30

    # Verify task in DB retains original ID
    get_task = await client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert get_task.json()["id"] == task_id
    assert get_task.json()["remaining_effort"] == 30

@pytest.mark.asyncio
async def test_buffer_exhaustion_overflows_to_task_memory(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "lifecycle_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create Task 1 (takes 50m of buffer)
    t1 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Task 1", "estimated_duration": 60})
    await client.post(
        f"/api/v1/tasks/{t1.json()['id']}/progress",
        headers=headers,
        json={"completion_state": "PARTIALLY_COMPLETED", "remaining_duration_minutes": 50}
    )

    # Create Task 2 (needs 45m; daily buffer only has 10m left of 60m!)
    t2 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Task 2 Overrun", "estimated_duration": 90})
    t2_id = t2.json()["id"]

    prog2 = await client.post(
        f"/api/v1/tasks/{t2_id}/progress",
        headers=headers,
        json={"completion_state": "PARTIALLY_COMPLETED", "remaining_duration_minutes": 45}
    )
    assert prog2.status_code == 200
    p2_data = prog2.json()

    # PHASE GATE VERIFICATION: Buffer capacity respected, overflow routed to persistent Task Memory
    assert p2_data["destination"] == "TASK_MEMORY_BACKLOG"
    assert p2_data["task_id"] == t2_id
    assert "Buffer capacity exceeded" in p2_data["message"]

    # Verify task appears in Task Memory API
    mem_resp = await client.get("/api/v1/task-memory", headers=headers)
    assert mem_resp.status_code == 200
    mem_items = mem_resp.json()
    assert any(m["task_id"] == t2_id for m in mem_items)
    matched = next(m for m in mem_items if m["task_id"] == t2_id)
    assert matched["remaining_effort"] == 45
    assert matched["carryover_count"] >= 1

@pytest.mark.asyncio
async def test_blocked_task_handling(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "blocked_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    t = await client.post("/api/v1/tasks", headers=headers, json={"title": "Submit Patent Paper", "estimated_duration": 120})
    t_id = t.json()["id"]

    block_resp = await client.post(
        f"/api/v1/tasks/{t_id}/progress",
        headers=headers,
        json={
            "completion_state": "BLOCKED",
            "blocker_reason": "Waiting on Legal Department Review"
        }
    )
    assert block_resp.status_code == 200
    assert block_resp.json()["status"] == "blocked"
    assert block_resp.json()["destination"] == "BLOCKED_QUEUE"

@pytest.mark.asyncio
async def test_saturday_review_and_sunday_recovery(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "saturday_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Add 2 backlog tasks: 1 fits into Sunday, 1 will be planned
    t1 = await client.post("/api/v1/tasks", headers=headers, json={"title": "Backlog Task 1", "estimated_duration": 60, "priority": "P1"})
    # Overrun buffer into backlog
    await client.post(
        f"/api/v1/tasks/{t1.json()['id']}/progress",
        headers=headers,
        json={"completion_state": "MISSED"}
    )

    review_resp = await client.post("/api/v1/task-memory/saturday-review", headers=headers)
    assert review_resp.status_code == 200
    data = review_resp.json()

    assert data["policy_enforced"] == "SUNDAY_BACKLOG_RECOVERY_ONLY"
    assert data["net_usable_capacity_minutes"] > 0
    assert len(data["scheduled_backlog_items"]) >= 1
    assert data["scheduled_backlog_items"][0]["title"] == "Backlog Task 1"
