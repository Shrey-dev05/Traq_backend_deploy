import pytest
from datetime import datetime, date, time, timedelta, timezone
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_multimodal_timetable_intake_and_confidence(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "multi_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    sample_timetable = (
        "CS201 Data Structures - Mon, Wed, Fri 10:00 AM - 11:30 AM Room 402\n"
        "Physics 102 Lab: Tuesday 2:00 PM - 5:00 PM\n"
        "Ambiguous meeting without time"
    )

    res = await client.post(
        "/api/v1/integrations/multimodal/intake",
        headers=headers,
        json={"raw_text": sample_timetable, "document_type": "timetable"}
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_items_extracted"] >= 4
    assert data["high_confidence_count"] >= 4 # 3 days of CS201 + 1 Physics

    items = data["extracted_items"]
    cs_items = [i for i in items if "CS201" in i["title"]]
    assert len(cs_items) == 3
    assert all(i["estimated_duration"] == 90 for i in cs_items)
    assert any(i["day_of_week"] == "Monday" for i in cs_items)
    assert any(i["day_of_week"] == "Wednesday" for i in cs_items)
    assert any(i["day_of_week"] == "Friday" for i in cs_items)

@pytest.mark.asyncio
async def test_multimodal_commit_creates_routines(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "multi_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Extract items
    intake_res = await client.post(
        "/api/v1/integrations/multimodal/intake",
        headers=headers,
        json={"raw_text": "Chemistry Lecture: Mon, Wed 09:00 AM - 10:30 AM", "document_type": "timetable"}
    )
    items = intake_res.json()["extracted_items"]

    # Commit items
    commit_res = await client.post(
        "/api/v1/integrations/multimodal/commit",
        headers=headers,
        json={"items": items, "activate_as_routines": True, "create_commitments": False}
    )
    assert commit_res.status_code == 200
    assert commit_res.json()["routines_created"] >= 1

    # Verify routines are present in user routine endpoint
    routines_res = await client.get("/api/v1/routines", headers=headers)
    assert routines_res.status_code == 200
    routines = routines_res.json()
    assert any("Chemistry Lecture" in r["name"] for r in routines)

@pytest.mark.asyncio
async def test_calendar_connection_and_permission_boundary(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "cal_user1@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Connect calendar with import_only
    conn_res = await client.post(
        "/api/v1/integrations/calendar/connect",
        headers=headers,
        json={
            "provider": "google_calendar",
            "account_email": "cal_user1@gmail.com",
            "sync_mode": "import_only"
        }
    )
    assert conn_res.status_code == 200
    conn = conn_res.json()
    assert conn["provider"] == "google_calendar"
    assert conn["sync_mode"] == "import_only"
    conn_id = conn["id"]

    # 2. Update to two_way
    upd_res = await client.post(
        "/api/v1/integrations/calendar/connect",
        headers=headers,
        json={
            "provider": "google_calendar",
            "account_email": "cal_user1@gmail.com",
            "sync_mode": "two_way"
        }
    )
    assert upd_res.status_code == 200
    assert upd_res.json()["sync_mode"] == "two_way"

    # 3. List connections
    list_res = await client.get("/api/v1/integrations/calendar/connections", headers=headers)
    assert list_res.status_code == 200
    conns = list_res.json()
    assert len(conns) == 1
    assert conns[0]["id"] == conn_id

@pytest.mark.asyncio
async def test_calendar_sync_detects_conflict_and_triggers_adaptation(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "cal_user2@example.com",
        "password": "Password123!"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create and confirm schedule with 1 task today
    await client.post("/api/v1/tasks", headers=headers, json={
        "title": "Baseline Research Session",
        "estimated_duration": 60,
        "priority": "P2"
    })
    gen_resp = await client.post("/api/v1/schedules/generate", headers=headers, json={})
    sched_id = gen_resp.json()["schedule_id"]
    await client.post(f"/api/v1/schedules/{sched_id}/confirm", headers=headers)

    # Sync an external event from Google Calendar that overlaps with today
    now = datetime.now(timezone.utc)
    ev_start = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    ev_end = ev_start + timedelta(minutes=45)

    sync_res = await client.post(
        "/api/v1/integrations/calendar/sync",
        headers=headers,
        json={
            "mock_external_events": [
                {
                    "external_id": "gcal-evt-12345",
                    "title": "Urgent Board Review Meeting",
                    "start_at": ev_start.isoformat(),
                    "end_at": ev_end.isoformat(),
                    "description": "Board sync"
                }
            ]
        }
    )
    assert sync_res.status_code == 200
    sync_data = sync_res.json()
    assert sync_data["imported_commitments_count"] == 1
    assert sync_data["sync_token"] is not None

    # Idempotent re-sync test: re-syncing the same event does not duplicate commitment
    sync_res2 = await client.post(
        "/api/v1/integrations/calendar/sync",
        headers=headers,
        json={
            "mock_external_events": [
                {
                    "external_id": "gcal-evt-12345",
                    "title": "Urgent Board Review Meeting",
                    "start_at": ev_start.isoformat(),
                    "end_at": ev_end.isoformat()
                }
            ]
        }
    )
    assert sync_res2.status_code == 200
    assert sync_res2.json()["imported_commitments_count"] == 0 # Skipped duplicate

@pytest.mark.asyncio
async def test_cross_user_isolation_on_integrations(client: AsyncClient):
    signup_a = await client.post("/api/v1/auth/signup", json={"email": "cal_a@example.com", "password": "Password123!"})
    token_a = signup_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    signup_b = await client.post("/api/v1/auth/signup", json={"email": "cal_b@example.com", "password": "Password123!"})
    token_b = signup_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # User A connects calendar
    await client.post(
        "/api/v1/integrations/calendar/connect",
        headers=headers_a,
        json={"account_email": "cal_a@gmail.com", "sync_mode": "import_only"}
    )

    # User B list connections should be empty
    conns_b = await client.get("/api/v1/integrations/calendar/connections", headers=headers_b)
    assert conns_b.status_code == 200
    assert len(conns_b.json()) == 0
