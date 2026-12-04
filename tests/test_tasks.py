import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_task_crud_lifecycle(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "task_crud_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Create Task
    task_payload = {
        "title": "Prepare Q3 Financial Analysis",
        "category": "work",
        "priority": "P1",
        "cognitive_load": "deep_work",
        "estimated_duration": 180,
        "splittable": True,
        "min_session_duration": 60,
        "preferred_window": "morning"
    }
    create_resp = await client.post("/api/v1/tasks", headers=headers, json=task_payload)
    assert create_resp.status_code == 201
    task = create_resp.json()
    task_id = task["id"]
    assert task["title"] == "Prepare Q3 Financial Analysis"
    assert task["remaining_effort"] == 180
    assert task["status"] == "inbox"

    # 2. List Tasks
    list_resp = await client.get("/api/v1/tasks?priority=P1", headers=headers)
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    # 3. Update Task
    update_resp = await client.put(f"/api/v1/tasks/{task_id}", headers=headers, json={
        "remaining_effort": 90,
        "status": "in_progress"
    })
    assert update_resp.status_code == 200
    assert update_resp.json()["remaining_effort"] == 90
    assert update_resp.json()["status"] == "in_progress"

    # 4. Delete Task
    del_resp = await client.delete(f"/api/v1/tasks/{task_id}", headers=headers)
    assert del_resp.status_code == 204

@pytest.mark.asyncio
async def test_task_natural_language_extraction(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "task_extract_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    prompt = "I need to complete deep work on backend API architecture, takes about 2 hours, urgent priority"
    resp = await client.post(
        "/api/v1/tasks/extract-from-text",
        headers=headers,
        json={"text": prompt}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "backend API architecture" in data["title"]
    assert data["estimated_duration"] == 120
    assert data["priority"] == "P1"
    assert data["cognitive_load"] == "deep_work"
    assert "deadline" in data["unknown_fields"]  # Deadline was not specified, correctly marked unknown!

@pytest.mark.asyncio
async def test_subtask_breakdown_flow(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "breakdown_user@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create a 3-hour large task
    create_resp = await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Comprehensive Annual Tax Audit",
        "estimated_duration": 180,
        "priority": "P2"
    })
    parent_id = create_resp.json()["id"]

    # Request suggested breakdown
    breakdown_resp = await client.post(f"/api/v1/tasks/{parent_id}/suggest-breakdown", headers=headers)
    assert breakdown_resp.status_code == 200
    b_data = breakdown_resp.json()
    assert b_data["parent_duration"] == 180
    assert len(b_data["suggested_subtasks"]) == 3
    assert b_data["requires_user_approval"] is True

    # User approves breakdown
    apply_resp = await client.post(f"/api/v1/tasks/{parent_id}/apply-breakdown", headers=headers)
    assert apply_resp.status_code == 200
    subtasks = apply_resp.json()
    assert len(subtasks) == 3

    # Check dependencies: Subtask 2 depends on Subtask 1
    assert subtasks[1]["dependencies"] == [subtasks[0]["id"]]
    assert subtasks[2]["dependencies"] == [subtasks[1]["id"]]

    # Parent task is marked completed/archived
    parent_get = await client.get(f"/api/v1/tasks/{parent_id}", headers=headers)
    assert parent_get.json()["status"] == "completed"

@pytest.mark.asyncio
async def test_cross_user_task_isolation(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={"email": "task_a@example.com", "password": "Password123!"})
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    signup_b = await client.post("/api/v1/auth/signup", json={"email": "task_b@example.com", "password": "Password123!"})
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # User A creates a task
    t_a = await client.post("/api/v1/tasks", headers=headers_a, json={"title": "Private Task A", "estimated_duration": 45})
    task_id_a = t_a.json()["id"]

    # User B cannot access Task A
    get_b = await client.get(f"/api/v1/tasks/{task_id_a}", headers=headers_b)
    assert get_b.status_code == 404

    # User B cannot update Task A
    put_b = await client.put(f"/api/v1/tasks/{task_id_a}", headers=headers_b, json={"title": "Hacked Title"})
    assert put_b.status_code == 404

    # User B cannot delete Task A
    del_b = await client.delete(f"/api/v1/tasks/{task_id_a}", headers=headers_b)
    assert del_b.status_code == 404
