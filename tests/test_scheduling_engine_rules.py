from datetime import date, datetime, time, timedelta, timezone
import pytest
from httpx import AsyncClient

from app.ai.task_understanding import task_understanding_service
from app.scheduling.constraints import (
    FreeSlot,
    HardConstraintConfig,
    SchedulingTaskSpec,
    extract_task_time_intent,
)
from app.scheduling.optimizer import ortools_optimizer


async def _signup_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123", "timezone": "UTC"}
    await client.post("/api/v1/auth/signup", json=payload)
    login = await client.post("/api/v1/auth/login", json=payload)
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def _next_weekday() -> date:
    d = date.today()
    while d.weekday() == 6:  # avoid Sunday catch-up policy
        d += timedelta(days=1)
    return d


def test_extract_task_time_intent_fixed_vs_window():
    mode_fixed, s1, e1 = extract_task_time_intent("Time: 12:00 PM - 02:00 PM")
    assert mode_fixed == "fixed"
    assert (s1, e1) == (720, 840)

    mode_win, s2, e2 = extract_task_time_intent("Window: 12:00 PM - 04:00 PM")
    assert mode_win == "window"
    assert (s2, e2) == (720, 960)

    mode_free, s3, e3 = extract_task_time_intent("Study DSA any time between 12pm and 4pm for 1 hour")
    assert mode_free == "window"
    assert (s3, e3) == (720, 960)

    mode_none, s4, e4 = extract_task_time_intent("Finish quarterly report")
    assert mode_none == "none"
    assert (s4, e4) == (None, None)


def test_deterministic_parser_separates_fixed_and_flexible_window():
    fixed_items = task_understanding_service._deterministic_parse_smart_tasks(
        "Study math from 1pm to 3pm"
    )
    assert len(fixed_items) == 1
    assert fixed_items[0].time_mode == "fixed"
    assert fixed_items[0].duration_minutes == 120
    assert fixed_items[0].explicit_start_hhmm == "13:00"
    assert fixed_items[0].explicit_end_hhmm == "15:00"
    assert fixed_items[0].scheduled_today is True

    win_items = task_understanding_service._deterministic_parse_smart_tasks(
        "Do DSA any time between 12pm and 4pm for 1 hour"
    )
    assert len(win_items) == 1
    assert win_items[0].time_mode == "window"
    assert win_items[0].duration_minutes == 60
    assert win_items[0].explicit_start_hhmm is None
    assert win_items[0].explicit_end_hhmm is None
    assert win_items[0].window_time_12h == "12:00 PM - 04:00 PM"
    assert win_items[0].scheduled_today is False


def test_optimizer_enforces_flexible_window_and_deterministic_repeatability():
    target_d = _next_weekday()
    horizon_start = datetime.combine(target_d, time.min, tzinfo=timezone.utc)
    free_slots = [
        FreeSlot(
            slot_index=0,
            target_date=target_d,
            start_at=horizon_start + timedelta(hours=9),
            end_at=horizon_start + timedelta(hours=18),
            duration_minutes=9 * 60,
            is_sunday=False,
            time_of_day="morning",
        )
    ]
    tasks = [
        SchedulingTaskSpec(
            task_id="t_win",
            title="DSA inside window",
            duration_minutes=60,
            priority="P2",
            cognitive_load="deep_work",
            preferred_window="any",
            splittable=False,
            min_session_duration=30,
            time_mode="window",
            window_start_min=12 * 60,
            window_end_min=16 * 60,
        ),
        SchedulingTaskSpec(
            task_id="t_flex",
            title="Morning review",
            duration_minutes=60,
            priority="P3",
            cognitive_load="light",
            preferred_window="morning",
            splittable=False,
            min_session_duration=30,
            time_mode="preference_only",
        ),
    ]

    blocks1, unsched1, diag1 = ortools_optimizer.solve(
        tasks=tasks,
        free_slots=free_slots,
        horizon_start=horizon_start,
        config=HardConstraintConfig(),
    )
    blocks2, unsched2, _ = ortools_optimizer.solve(
        tasks=list(reversed(tasks)),
        free_slots=free_slots,
        horizon_start=horizon_start,
        config=HardConstraintConfig(),
    )
    assert unsched1 == []
    assert unsched2 == []
    assert diag1["solver_status"] in ("OPTIMAL", "FEASIBLE")

    win_block = next(b for b in blocks1 if b.reference_id == "t_win")
    assert win_block.duration_minutes == 60
    assert win_block.start_at >= horizon_start + timedelta(hours=12)
    assert win_block.end_at <= horizon_start + timedelta(hours=16)
    assert win_block.metadata["time_mode"] == "window"
    assert "reason_code" in win_block.metadata

    # Same placements even when input order is reversed
    map1 = {b.reference_id: (b.start_at, b.end_at) for b in blocks1}
    map2 = {b.reference_id: (b.start_at, b.end_at) for b in blocks2}
    assert map1 == map2


def test_optimizer_prioritizes_tight_deadline_slack_and_rejects_missed_deadlines():
    target_d = _next_weekday()
    horizon_start = datetime.combine(target_d, time.min, tzinfo=timezone.utc)
    # Only a 2-hour window 09:00-11:00 available on target_d
    free_slots = [
        FreeSlot(
            slot_index=0,
            target_date=target_d,
            start_at=horizon_start + timedelta(hours=9),
            end_at=horizon_start + timedelta(hours=11),
            duration_minutes=2 * 60,
            is_sunday=False,
            time_of_day="morning",
        ),
        FreeSlot(
            slot_index=1,
            target_date=target_d,
            start_at=horizon_start + timedelta(hours=15),
            end_at=horizon_start + timedelta(hours=18),
            duration_minutes=3 * 60,
            is_sunday=False,
            time_of_day="afternoon",
        ),
    ]
    t_urgent = SchedulingTaskSpec(
        task_id="t_urgent",
        title="Tight Deadline",
        duration_minutes=90,
        priority="P2",
        cognitive_load="deep_work",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        deadline=horizon_start + timedelta(hours=11),
        time_mode="deadline",
    )
    t_loose = SchedulingTaskSpec(
        task_id="t_loose",
        title="Later Deadline",
        duration_minutes=90,
        priority="P2",
        cognitive_load="deep_work",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        deadline=horizon_start + timedelta(hours=20),
        time_mode="deadline",
    )
    t_impossible = SchedulingTaskSpec(
        task_id="t_impossible",
        title="Past Deadline",
        duration_minutes=60,
        priority="P1",
        cognitive_load="medium",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        deadline=horizon_start + timedelta(hours=8),  # before earliest slot 09:00
        time_mode="deadline",
    )

    blocks, unscheduled, _ = ortools_optimizer.solve(
        tasks=[t_loose, t_urgent, t_impossible],
        free_slots=free_slots,
        horizon_start=horizon_start,
        config=HardConstraintConfig(),
    )
    by_id = {b.reference_id: b for b in blocks}
    assert by_id["t_urgent"].end_at <= t_urgent.deadline
    assert by_id["t_loose"].end_at <= t_loose.deadline
    # Flush packing: t_urgent starts cleanly at 09:00 without orphan gap
    assert by_id["t_urgent"].start_at == horizon_start + timedelta(hours=9)
    assert "t_impossible" not in by_id
    assert any(u.task_id == "t_impossible" for u in unscheduled)


def test_optimizer_never_moves_or_resizes_locked_task():
    target_d = _next_weekday()
    horizon_start = datetime.combine(target_d, time.min, tzinfo=timezone.utc)
    free_slots = [
        FreeSlot(
            slot_index=0,
            target_date=target_d,
            start_at=horizon_start + timedelta(hours=9),
            end_at=horizon_start + timedelta(hours=18),
            duration_minutes=9 * 60,
            is_sunday=False,
            time_of_day="morning",
        )
    ]
    locked_task = SchedulingTaskSpec(
        task_id="t_locked",
        title="Pinned Lecture",
        duration_minutes=90,
        priority="P3",
        cognitive_load="light",
        preferred_window="any",
        splittable=True,
        min_session_duration=30,
        is_locked=True,
        existing_start_at=horizon_start + timedelta(hours=14),
        time_mode="fixed",
    )
    urgent_task = SchedulingTaskSpec(
        task_id="t_p1",
        title="Important Assignment",
        duration_minutes=120,
        priority="P1",
        cognitive_load="deep_work",
        preferred_window="afternoon",
        splittable=True,
        min_session_duration=30,
        time_mode="preference_only",
    )

    blocks, unscheduled, _ = ortools_optimizer.solve(
        tasks=[locked_task, urgent_task],
        free_slots=free_slots,
        horizon_start=horizon_start,
        config=HardConstraintConfig(),
    )
    assert unscheduled == []
    locked_blocks = [b for b in blocks if b.reference_id == "t_locked"]
    assert len(locked_blocks) == 1
    assert locked_blocks[0].start_at == horizon_start + timedelta(hours=14)
    assert locked_blocks[0].end_at == horizon_start + timedelta(hours=15, minutes=30)
    assert locked_blocks[0].is_locked is True
    assert locked_blocks[0].metadata["reason_code"] in (
        "preserved_existing_placement",
        "manual_fixed_placement",
    )


def test_optimizer_assigns_tasks_into_available_focus_windows_first():
    target_d = _next_weekday()
    horizon_start = datetime.combine(target_d, time.min, tzinfo=timezone.utc)
    # Full free day 07:00 - 21:00, but user's configured Focus Window is 14:00 - 17:00
    free_slots = [
        FreeSlot(
            slot_index=0,
            target_date=target_d,
            start_at=horizon_start + timedelta(hours=7),
            end_at=horizon_start + timedelta(hours=21),
            duration_minutes=14 * 60,
            is_sunday=False,
            time_of_day="morning",
        )
    ]
    t1 = SchedulingTaskSpec(
        task_id="t_focus_1",
        title="System Architecture",
        duration_minutes=60,
        priority="P1",
        cognitive_load="deep_work",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        time_mode="duration_only",
    )
    t2 = SchedulingTaskSpec(
        task_id="t_focus_2",
        title="API Code Review",
        duration_minutes=60,
        priority="P2",
        cognitive_load="medium",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        time_mode="duration_only",
    )
    t3 = SchedulingTaskSpec(
        task_id="t_overflow",
        title="Routine Inbox Cleanup",
        duration_minutes=60,
        priority="P4",
        cognitive_load="light",
        preferred_window="any",
        splittable=False,
        min_session_duration=30,
        time_mode="duration_only",
    )

    blocks, unscheduled, _ = ortools_optimizer.solve(
        tasks=[t1, t2, t3],
        free_slots=free_slots,
        horizon_start=horizon_start,
        config=HardConstraintConfig(transition_buffer_minutes=15),
        focus_start_min=14 * 60,
        focus_end_min=17 * 60,
        focus_windows=[(14 * 60, 17 * 60)],
    )
    assert unscheduled == []
    by_id = {b.reference_id: b for b in blocks}

    # Both high-priority/medium tasks pack tightly inside the 14:00-17:00 Focus Window FIRST!
    assert by_id["t_focus_1"].start_at == horizon_start + timedelta(hours=14)
    assert by_id["t_focus_1"].end_at == horizon_start + timedelta(hours=15)
    assert by_id["t_focus_1"].metadata["reason_code"] == "energy_match"

    assert by_id["t_focus_2"].start_at == horizon_start + timedelta(hours=15, minutes=15)
    assert by_id["t_focus_2"].end_at == horizon_start + timedelta(hours=16, minutes=15)
    assert by_id["t_focus_2"].metadata["reason_code"] == "energy_match"

    # Third task (overflow outside remaining 30m in focus) spills cleanly to flush open morning slot 07:00
    assert by_id["t_overflow"].start_at == horizon_start + timedelta(hours=7)


@pytest.mark.asyncio
async def test_plan_my_day_api_uses_configured_profile_focus_windows(client: AsyncClient):
    headers = await _signup_headers(client, "focus_window_plan_user@example.com")
    target_d = _next_weekday()

    # Configure explicit Focus Window 14:00 - 17:00 in ProductivityProfile
    prof_resp = await client.put(
        "/api/v1/productivity/profile",
        headers=headers,
        json={
            "focus_windows": [
                {"start": "14:00", "end": "17:00", "label": "Deep Work Focus"}
            ],
            "energy_peak_start": "14:00",
            "energy_peak_end": "17:00",
        },
    )
    assert prof_resp.status_code == 200

    # Create two inbox tasks without fixed clock times
    r1 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Build Optimizer Model",
            "category": "work",
            "priority": "P1",
            "cognitive_load": "deep_work",
            "estimated_duration": 60,
            "preferred_window": "any",
        },
    )
    assert r1.status_code == 201
    t1 = r1.json()

    r2 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Write Integration Specs",
            "category": "work",
            "priority": "P2",
            "cognitive_load": "medium",
            "estimated_duration": 60,
            "preferred_window": "any",
        },
    )
    assert r2.status_code == 201
    t2 = r2.json()

    gen_resp = await client.post(
        "/api/v1/schedules/optimize",
        headers=headers,
        json={
            "start_date": target_d.isoformat(),
            "days": 1,
            "current_time_hhmm": "08:00",
            "respect_current_time": True,
            "apply_minimum_disruption": False,
        },
    )
    assert gen_resp.status_code == 200
    body = gen_resp.json()
    by_id = {b["reference_id"]: b for b in body["blocks"]}

    assert t1["id"] in by_id and t2["id"] in by_id
    # Both tasks must be placed inside 14:00 - 17:00 instead of 08:00 AM!
    assert by_id[t1["id"]]["start_at"] >= f"{target_d.isoformat()}T14:00:00"
    assert by_id[t1["id"]]["end_at"] <= f"{target_d.isoformat()}T17:00:00"
    assert by_id[t2["id"]]["start_at"] >= f"{target_d.isoformat()}T14:00:00"
    assert by_id[t2["id"]]["end_at"] <= f"{target_d.isoformat()}T17:00:00"


@pytest.mark.asyncio
async def test_plan_my_day_preserves_locked_blocks_even_without_minimum_disruption(client: AsyncClient):
    headers = await _signup_headers(client, "locked_block_preserve@example.com")
    target_d = _next_weekday()

    # Create two tasks: locked fixed task (2h) + inbox P1 task (1h)
    r1 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Locked Deep Work",
            "description": "Fixed focus",
            "category": "study",
            "priority": "P2",
            "cognitive_load": "deep_work",
            "estimated_duration": 120,
            "preferred_window": "afternoon",
        },
    )
    assert r1.status_code == 201
    t_locked = r1.json()

    r2 = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "Urgent Prep",
            "category": "work",
            "priority": "P1",
            "cognitive_load": "medium",
            "estimated_duration": 60,
            "preferred_window": "any",
        },
    )
    assert r2.status_code == 201
    t_other = r2.json()

    # Commit t_locked to 13:00-15:00 as a locked confirmed block
    lock_start = f"{target_d.isoformat()}T13:00:00Z"
    lock_end = f"{target_d.isoformat()}T15:00:00Z"
    commit_resp = await client.post(
        "/api/v1/schedules/commit-blocks",
        headers=headers,
        json={
            "target_date": target_d.isoformat(),
            "blocks": [
                {
                    "task_id": t_locked["id"],
                    "title": t_locked["title"],
                    "start_at": lock_start,
                    "end_at": lock_end,
                }
            ],
        },
    )
    assert commit_resp.status_code == 200

    # Mark block locked explicitly via direct DB session or check lock preservation; commit_blocks sets is_locked=False unless updated,
    # Wait: test fixed description protection OR lock protection via edit endpoint if present!
    # Also patch description to "Time: 01:00 PM - 03:00 PM" to verify fixed-time protection on /schedules/generate.
    patch_resp = await client.put(
        f"/api/v1/tasks/{t_locked['id']}",
        headers=headers,
        json={"description": "Time: 01:00 PM - 03:00 PM"},
    )
    assert patch_resp.status_code == 200

    gen1 = await client.post(
        "/api/v1/schedules/generate",
        headers=headers,
        json={
            "start_date": target_d.isoformat(),
            "days": 1,
            "apply_minimum_disruption": False,
        },
    )
    assert gen1.status_code == 200
    data1 = gen1.json()
    locked_blocks = [b for b in data1["blocks"] if b["reference_id"] == t_locked["id"]]
    assert len(locked_blocks) == 1
    assert locked_blocks[0]["start_at"].startswith(f"{target_d.isoformat()}T13:00")
    assert locked_blocks[0]["end_at"].startswith(f"{target_d.isoformat()}T15:00")
    assert locked_blocks[0]["is_locked"] is True

    # Repeat generate -> deterministic identical schedule
    gen2 = await client.post(
        "/api/v1/schedules/generate",
        headers=headers,
        json={
            "start_date": target_d.isoformat(),
            "days": 1,
            "apply_minimum_disruption": False,
        },
    )
    assert gen2.status_code == 200
    data2 = gen2.json()
    seq1 = [(b["reference_id"], b["start_at"], b["end_at"]) for b in data1["blocks"]]
    seq2 = [(b["reference_id"], b["start_at"], b["end_at"]) for b in data2["blocks"]]
    assert seq1 == seq2
    assert any(b["reference_id"] == t_other["id"] for b in data1["blocks"])


@pytest.mark.asyncio
async def test_slot_suggester_enforces_deadlines_dependencies_and_windows(client: AsyncClient):
    headers = await _signup_headers(client, "slot_rules_user@example.com")
    target_d = _next_weekday()

    # Prerequisite task (1h) inside 12:00 PM - 04:00 PM window
    t_a = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Design schema",
                "description": "Window: 12:00 PM - 04:00 PM",
                "category": "work",
                "priority": "P2",
                "cognitive_load": "deep_work",
                "estimated_duration": 60,
                "preferred_window": "afternoon",
            },
        )
    ).json()

    # Dependent task (1h) depends on Design schema, must finish before 18:00
    dl_iso = f"{target_d.isoformat()}T18:00:00Z"
    t_b = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Write migrations",
                "category": "work",
                "priority": "P1",
                "cognitive_load": "medium",
                "estimated_duration": 60,
                "preferred_window": "any",
                "deadline": dl_iso,
                "dependencies": [t_a["id"]],
            },
        )
    ).json()

    # Impossible deadline task (needs 60m before 09:00 when current time is 11:00)
    t_late = (
        await client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "title": "Missed morning cutoff",
                "category": "work",
                "priority": "P1",
                "cognitive_load": "light",
                "estimated_duration": 60,
                "deadline": f"{target_d.isoformat()}T09:00:00Z",
            },
        )
    ).json()

    resp = await client.post(
        "/api/v1/ai/suggest-task-slots",
        headers=headers,
        json={
            "task_ids": [t_b["id"], t_a["id"], t_late["id"]],
            "target_date": target_d.isoformat(),
            "current_time_hhmm": "11:00",
            "include_ai_reasoning": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    by_id = {s["task_id"]: s for s in body["suggestions"]}

    # Prerequisite t_a fits inside [12:00, 16:00] even though t_b is P1!
    assert t_a["id"] in by_id
    assert by_id[t_a["id"]]["start_time_hhmm"] >= "12:00"
    assert by_id[t_a["id"]]["end_time_hhmm"] <= "16:00"

    # Dependent t_b starts strictly after t_a ends + buffer, and before 18:00 deadline
    assert t_b["id"] in by_id
    assert by_id[t_b["id"]]["start_at_iso"] >= by_id[t_a["id"]]["end_at_iso"]
    assert by_id[t_b["id"]]["end_at_iso"] <= dl_iso

    # Past-deadline task is unplaced, never suggested past deadline
    assert t_late["id"] not in by_id
    assert any(u["task_id"] == t_late["id"] for u in body["unplaced_tasks"])
