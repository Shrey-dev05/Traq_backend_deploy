import pytest
from datetime import date
from httpx import AsyncClient
from app.services.availability_service import AvailabilityEngine

def test_interval_merging_and_zero_double_counting():
    engine = AvailabilityEngine()

    # Case 1: Overlapping intervals (e.g. 09:00-11:00 and 10:00-12:00)
    # 09:00 = 540, 11:00 = 660, 10:00 = 600, 12:00 = 720
    intervals = [(540, 660), (600, 720)]
    merged = engine.merge_intervals(intervals)
    assert merged == [(540, 720)]
    assert sum(e - s for s, e in merged) == 180  # 3 hours, NOT 2+2=4 hours (No double counting)

    # Case 2: Contiguous intervals (e.g. 13:00-14:00 and 14:00-15:00)
    intervals2 = [(780, 840), (840, 900)]
    merged2 = engine.merge_intervals(intervals2)
    assert merged2 == [(780, 900)]

    # Case 3: Multiple interleaved intervals
    intervals3 = [(100, 200), (300, 400), (150, 250), (50, 80)]
    merged3 = engine.merge_intervals(intervals3)
    assert merged3 == [(50, 80), (100, 250), (300, 400)]

def test_interval_inversion():
    engine = AvailabilityEngine()
    # Occupied: [0, 420] (Sleep until 7 AM), [1380, 1440] (Sleep after 11 PM), [540, 720] (Work)
    occupied = [(0, 420), (540, 720), (1380, 1440)]
    free = engine.invert_intervals(occupied, 0, 1440)
    assert free == [(420, 540), (720, 1380)]
    # 420 to 540 is 7:00 AM to 9:00 AM (120 mins)
    # 720 to 1380 is 12:00 PM to 11:00 PM (660 mins)
    assert sum(e - s for s, e in free) == 780

@pytest.mark.asyncio
async def test_availability_api_endpoint(client: AsyncClient):
    signup_resp = await client.post("/api/v1/auth/signup", json={
        "email": "avail_user@example.com",
        "password": "Password123!",
        "full_name": "Availability User"
    })
    token = signup_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    today_str = date.today().isoformat()
    resp = await client.get(f"/api/v1/availability?start_date={today_str}", headers=headers)
    assert resp.status_code == 200
    data = resp.json()

    assert data["start_date"] == today_str
    assert len(data["days"]) == 7  # 7-day forecast
    day0 = data["days"][0]
    assert day0["sleep_minutes"] == 480  # 8 hours sleep default (23:00 to 07:00)
    assert day0["raw_free_minutes"] > 0
    assert day0["reserved_buffer_minutes"] == 60  # Default 60 min daily buffer
    assert day0["usable_work_minutes"] <= 360     # Capped by 6h default focus max
    assert "usable capacity" in day0["explainable_summary"].lower()
