from datetime import datetime, date, time, timedelta, timezone
import io
import types
import wave
import pytest
from httpx import AsyncClient

from app.schemas.reminder import RecurrenceRuleSchema
from app.services.reminder_service import compute_next_occurrence, generate_upcoming_occurrences


async def _auth(client: AsyncClient, email: str, tz: str = "Asia/Kolkata") -> dict:
    res = await client.post(
        "/api/v1/auth/signup",
        json={"email": email, "password": "StrongPassword123!", "timezone": tz},
    )
    if res.status_code == 201:
        return {"Authorization": f"Bearer {res.json()['access_token']}"}
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


@pytest.mark.asyncio
async def test_reminder_crud_unscheduled_validation_and_user_isolation(client: AsyncClient):
    # Unauthenticated blocked
    unauth = await client.get("/api/v1/reminders")
    assert unauth.status_code == 401

    h_a = await _auth(client, "rem_user_a@example.com")
    h_b = await _auth(client, "rem_user_b@example.com")

    # Reject invalid timezone, blank title, and recurring without time
    assert (
        await client.post(
            "/api/v1/reminders",
            headers=h_a,
            json={"title": "  ", "timezone": "Asia/Kolkata"},
        )
    ).status_code == 422

    assert (
        await client.post(
            "/api/v1/reminders",
            headers=h_a,
            json={"title": "Buy milk", "timezone": "Invalid/Zone"},
        )
    ).status_code == 422

    assert (
        await client.post(
            "/api/v1/reminders",
            headers=h_a,
            json={
                "title": "Daily Stretch",
                "timezone": "Asia/Kolkata",
                "recurrence_rule": {"frequency": "daily", "interval": 1},
            },
        )
    ).status_code == 422

    # Create unscheduled reminder
    unsched = await client.post(
        "/api/v1/reminders",
        headers=h_a,
        json={"title": "Buy milk at market", "notes": "Full cream", "category": "errand"},
    )
    assert unsched.status_code == 201
    u_data = unsched.json()
    assert u_data["status"] == "unscheduled"
    assert u_data["remind_at"] is None
    assert u_data["version"] == 1

    # Create scheduled reminder with explicit UTC instant
    due = (datetime.now(timezone.utc) + timedelta(hours=3)).replace(microsecond=0)
    sched = await client.post(
        "/api/v1/reminders",
        headers=h_a,
        json={
            "title": "Submit assignment",
            "remind_at": due.isoformat(),
            "timezone": "Asia/Kolkata",
            "source": "text",
            "idempotency_key": "rem-create-1",
        },
    )
    assert sched.status_code == 201
    s_data = sched.json()
    assert s_data["status"] == "scheduled"
    assert s_data["remind_at"].endswith(("Z", "+00:00"))

    # Idempotent create replay
    sched_dup = await client.post(
        "/api/v1/reminders",
        headers=h_a,
        json={
            "title": "Submit assignment",
            "remind_at": due.isoformat(),
            "timezone": "Asia/Kolkata",
            "source": "text",
            "idempotency_key": "rem-create-1",
        },
    )
    assert sched_dup.status_code == 201
    assert sched_dup.json()["id"] == s_data["id"]

    # User B cannot read, update, complete, snooze, dismiss, convert, or delete User A's reminder
    rid = s_data["id"]
    assert (await client.get(f"/api/v1/reminders/{rid}", headers=h_b)).status_code == 404
    assert (
        await client.patch(f"/api/v1/reminders/{rid}", headers=h_b, json={"title": "Hacked"})
    ).status_code == 404
    assert (await client.post(f"/api/v1/reminders/{rid}/complete", headers=h_b, json={})).status_code == 404
    assert (await client.post(f"/api/v1/reminders/{rid}/snooze", headers=h_b, json={})).status_code == 404
    assert (await client.post(f"/api/v1/reminders/{rid}/dismiss", headers=h_b, json={})).status_code == 404
    assert (
        await client.post(f"/api/v1/reminders/{rid}/convert-to-task", headers=h_b, json={})
    ).status_code == 404
    assert (await client.delete(f"/api/v1/reminders/{rid}", headers=h_b)).status_code == 404

    # Edit & optimistic version conflict (409)
    upd = await client.patch(
        f"/api/v1/reminders/{rid}",
        headers=h_a,
        json={"title": "Submit CS assignment", "expected_version": 1},
    )
    assert upd.status_code == 200
    assert upd.json()["version"] == 2

    stale = await client.patch(
        f"/api/v1/reminders/{rid}",
        headers=h_a,
        json={"title": "Stale Offline Edit", "expected_version": 1},
    )
    assert stale.status_code == 409


@pytest.mark.asyncio
async def test_reminder_lifecycle_overdue_snooze_recurring_and_convert(client: AsyncClient):
    h = await _auth(client, "rem_lifecycle@example.com")

    # Create overdue reminder in the past -> stays visible under overdue filter
    past_due = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(microsecond=0)
    r_ov = await client.post(
        "/api/v1/reminders",
        headers=h,
        json={"title": "Pay electricity bill", "remind_at": past_due.isoformat(), "timezone": "Asia/Kolkata"},
    )
    assert r_ov.status_code == 201
    ov_id = r_ov.json()["id"]

    overdue_list = await client.get("/api/v1/reminders?section=overdue", headers=h)
    assert overdue_list.status_code == 200
    assert overdue_list.json()["counts"]["overdue"] == 1
    assert any(item["id"] == ov_id and item["is_overdue"] is True for item in overdue_list.json()["items"])

    # Snooze moves reminder back out of overdue
    snooze_res = await client.post(
        f"/api/v1/reminders/{ov_id}/snooze",
        headers=h,
        json={"snooze_minutes": 30, "idempotency_key": "snz-1"},
    )
    assert snooze_res.status_code == 200
    assert snooze_res.json()["status"] == "snoozed"
    assert snooze_res.json()["is_overdue"] is False

    # Idempotent snooze replay returns same timestamp
    snooze_dup = await client.post(
        f"/api/v1/reminders/{ov_id}/snooze",
        headers=h,
        json={"snooze_minutes": 60, "idempotency_key": "snz-1"},
    )
    assert snooze_dup.status_code == 200
    assert snooze_dup.json()["remind_at"] == snooze_res.json()["remind_at"]

    # Convert to task creates inbox Task once (never auto-schedules calendar block)
    conv1 = await client.post(
        f"/api/v1/reminders/{ov_id}/convert-to-task",
        headers=h,
        json={"estimated_duration": 30, "priority": "P1", "idempotency_key": "conv-1"},
    )
    assert conv1.status_code == 200
    assert conv1.json()["already_converted"] is False
    task_id = conv1.json()["task_id"]

    conv2 = await client.post(
        f"/api/v1/reminders/{ov_id}/convert-to-task",
        headers=h,
        json={"estimated_duration": 30, "priority": "P1"},
    )
    assert conv2.status_code == 200
    assert conv2.json()["already_converted"] is True
    assert conv2.json()["task_id"] == task_id

    # Verify task exists in inbox and zero schedule blocks were auto-allocated
    tasks_res = await client.get("/api/v1/tasks", headers=h)
    assert any(t["id"] == task_id and t["status"] == "inbox" for t in tasks_res.json())
    cur_sched = await client.get("/api/v1/schedules/current", headers=h)
    assert cur_sched.json() is None

    # Recurring reminder: completing occurrence advances to next occurrence without ending series
    future_due = (datetime.now(timezone.utc) + timedelta(hours=4)).replace(second=0, microsecond=0)
    rec = await client.post(
        "/api/v1/reminders",
        headers=h,
        json={
            "title": "Take vitamins",
            "remind_at": future_due.isoformat(),
            "timezone": "Asia/Kolkata",
            "recurrence_rule": {"frequency": "daily", "interval": 1},
        },
    )
    assert rec.status_code == 201
    rec_id = rec.json()["id"]
    first_occ = rec.json()["remind_at"]

    comp_one = await client.post(
        f"/api/v1/reminders/{rec_id}/complete",
        headers=h,
        json={"complete_series": False, "idempotency_key": "comp-rec-1"},
    )
    assert comp_one.status_code == 200
    assert comp_one.json()["status"] == "scheduled"
    assert comp_one.json()["remind_at"] > first_occ

    # Complete entire series -> terminal completed
    comp_all = await client.post(
        f"/api/v1/reminders/{rec_id}/complete",
        headers=h,
        json={"complete_series": True},
    )
    assert comp_all.status_code == 200
    assert comp_all.json()["status"] == "completed"


def test_recurrence_monthly_overflow_and_dst_preservation():
    # Monthly on the 31st across Feb -> last_day vs skip
    rule_last = RecurrenceRuleSchema(
        frequency="monthly", interval=1, day_of_month=31, monthly_overflow_policy="last_day"
    )
    jan31 = datetime(2026, 1, 31, 9, 0, tzinfo=timezone.utc)
    feb_occ = compute_next_occurrence(jan31, "UTC", rule_last)
    assert feb_occ == datetime(2026, 2, 28, 9, 0, tzinfo=timezone.utc)

    rule_skip = RecurrenceRuleSchema(
        frequency="monthly", interval=1, day_of_month=31, monthly_overflow_policy="skip"
    )
    mar_occ = compute_next_occurrence(jan31, "UTC", rule_skip)
    assert mar_occ == datetime(2026, 3, 31, 9, 0, tzinfo=timezone.utc)

    # DST transition in America/New_York: 9:00 AM local before & after spring-forward (2026-03-08)
    ny_rule = RecurrenceRuleSchema(frequency="daily", interval=1, local_time_hhmm="09:00")
    before_dst_utc = datetime(2026, 3, 7, 14, 0, tzinfo=timezone.utc)  # 09:00 EST (UTC-5)
    after_dst_utc = compute_next_occurrence(before_dst_utc, "America/New_York", ny_rule)
    assert after_dst_utc == datetime(2026, 3, 8, 13, 0, tzinfo=timezone.utc)  # 09:00 EDT (UTC-4)

    window = generate_upcoming_occurrences(
        before_dst_utc, "America/New_York", {"frequency": "daily", "interval": 1, "local_time_hhmm": "09:00"}, horizon_count=5
    )
    assert len(window) == 5
    assert len({dt.isoformat() for dt in window}) == 5  # zero duplicates


@pytest.mark.asyncio
async def test_ai_text_and_voice_parse_rules(client: AsyncClient, monkeypatch):
    h = await _auth(client, "rem_parse@example.com", tz="Asia/Kolkata")

    # Force deterministic fallback inside parse test so no live Groq dependency breaks offline CI
    from app.ai.model_router import model_router

    async def _fail_chat(*args, **kwargs):
        raise RuntimeError("offline-test")

    monkeypatch.setattr(model_router, "execute_chat", _fail_chat)

    ref_ist = "2026-12-04T10:00:00+05:30"

    # 1. No time supplied -> remind_at MUST stay None (never invented)
    no_time = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Buy milk when I reach the market", "reference_datetime": ref_ist},
    )
    assert no_time.status_code == 200
    assert no_time.json()["remind_at"] is None
    assert no_time.json()["location_reference"] == "market"

    # 2. Ambiguous bare hour "at 7" -> must ask clarification and leave remind_at None
    ambig = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Remind me to call Rahul at 7", "reference_datetime": ref_ist},
    )
    assert ambig.status_code == 200
    assert ambig.json()["remind_at"] is None
    assert ambig.json()["needs_clarification"] is True
    assert "7:00" in (ambig.json()["clarification_question"] or "")

    # 3. Clear relative date + time in Asia/Kolkata -> 2026-12-05 09:00 IST == 2026-12-05T03:30:00Z
    explicit = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={
            "text": "Remind me to submit my programming assignment tomorrow at 9 AM",
            "reference_datetime": ref_ist,
        },
    )
    assert explicit.status_code == 200
    assert explicit.json()["remind_at"].startswith("2026-12-05T03:30:00")
    assert explicit.json()["needs_clarification"] is False

    # 4. Morning phrase without configured preference -> asks clarification; with preference -> resolves
    morn_ask = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Remind me tomorrow morning to pack documents", "reference_datetime": ref_ist},
    )
    assert morn_ask.status_code == 200
    assert morn_ask.json()["needs_clarification"] is True

    morn_pref = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={
            "text": "Remind me tomorrow morning to pack documents",
            "reference_datetime": ref_ist,
            "morning_default_hhmm": "08:30",
        },
    )
    assert morn_pref.status_code == 200
    assert morn_pref.json()["remind_at"].startswith("2026-12-05T03:00:00")

    # Confirm parse never created any database records
    listed = await client.get("/api/v1/reminders", headers=h)
    assert listed.json()["total"] == 0

    # 5. Voice endpoint reuses STT and returns editable proposal (zero DB creation)
    from app.ai.groq_service import groq_service

    async def _mock_stt(**kwargs):
        return types.SimpleNamespace(
            text="Remind me to pay internet bill on the 5th of every month at 10 AM",
            language="en",
            duration=3.2,
        )

    monkeypatch.setattr(groq_service, "transcribe_audio", _mock_stt)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    audio_resp = await client.post(
        "/api/v1/reminders/parse-audio",
        headers=h,
        files={"file": ("voice.wav", wav_buf.getvalue(), "audio/wav")},
    )
    assert audio_resp.status_code == 200
    ap = audio_resp.json()
    assert ap["source"] == "voice"
    assert ap["transcript"].startswith("Remind me to pay internet bill")
    assert ap["recurrence"]["frequency"] == "monthly"
    assert ap["recurrence"]["day_of_month"] == 5
    assert (await client.get("/api/v1/reminders", headers=h)).json()["total"] == 0


@pytest.mark.asyncio
async def test_device_registration_delivery_sync_and_unregister(client: AsyncClient):
    h = await _auth(client, "rem_dev@example.com")

    reg = await client.post(
        "/api/v1/devices/register",
        headers=h,
        json={
            "device_id": "android-dev-pixel9",
            "platform": "android",
            "expo_push_token": "ExponentPushToken[test-token-1234]",
        },
    )
    assert reg.status_code == 200
    assert reg.json()["has_push_token"] is True

    due = (datetime.now(timezone.utc) + timedelta(hours=2)).replace(microsecond=0)
    rem = await client.post(
        "/api/v1/reminders",
        headers=h,
        json={"title": "Carry passport", "remind_at": due.isoformat()},
    )
    rid = rem.json()["id"]

    sync_res = await client.put(
        f"/api/v1/reminders/{rid}/delivery",
        headers=h,
        json={
            "device_id": "android-dev-pixel9",
            "entries": [
                {
                    "occurrence_key": rem.json()["occurrence_key"],
                    "local_notification_id": "local-notif-abc",
                    "scheduled_for": due.isoformat(),
                    "delivery_status": "scheduled",
                }
            ],
        },
    )
    assert sync_res.status_code == 200
    assert sync_res.json()["synced_count"] == 1

    unreg = await client.delete("/api/v1/devices/android-dev-pixel9", headers=h)
    assert unreg.status_code == 204
    # Re-deleting deactivated device is idempotent (204), unknown device returns 404
    assert (await client.delete("/api/v1/devices/android-dev-pixel9", headers=h)).status_code == 204
    assert (await client.delete("/api/v1/devices/never-registered-device", headers=h)).status_code == 404


@pytest.mark.asyncio
async def test_hinglish_and_voice_stt_reminder_extraction(client: AsyncClient, monkeypatch):
    h = await _auth(client, "rem_hinglish@example.com", tz="Asia/Kolkata")

    from app.ai.groq_service import groq_service
    from app.ai.model_router import model_router
    from app.ai.voice_service import QUICK_REMINDER_STT_PROMPT

    async def _fail_chat(*args, **kwargs):
        raise RuntimeError("offline-test")

    monkeypatch.setattr(model_router, "execute_chat", _fail_chat)

    ref_ist = "2026-12-04T10:00:00+05:30"

    # 1. Hinglish morning + contact + health ("Kal subah 8 baje mummy ko dawai dene ka yaad dilana")
    r1 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Kal subah 8 baje mummy ko dawai dene ka yaad dilana", "reference_datetime": ref_ist},
    )
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["remind_at"].startswith("2026-12-05T02:30:00")  # 08:00 IST == 02:30 UTC
    assert j1["needs_clarification"] is False
    assert j1["detected_language"] == "hinglish"
    assert j1["category"] == "health"
    assert (j1["contact_reference"] or "").lower() == "mummy"

    # 2. Hinglish fractional clock + evening + contact ("Aaj shaam saade 6 baje Rahul ko call karna")
    r2 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Aaj shaam saade 6 baje Rahul ko call karna", "reference_datetime": ref_ist},
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["remind_at"].startswith("2026-12-04T13:00:00")  # 18:30 IST == 13:00 UTC
    assert j2["contact_reference"] == "Rahul"
    assert j2["category"] == "personal"

    # 3. Hinglish countdown ("20 minute baad meeting ka yaad dilana")
    r3 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "20 minute baad meeting ka yaad dilana", "reference_datetime": ref_ist},
    )
    assert r3.status_code == 200
    assert r3.json()["remind_at"].startswith("2026-12-04T04:50:00")  # 10:20 IST == 04:50 UTC

    # 4. Parso + dopahar + location + errand ("Parso dopahar 2 baje market jake doodh lena")
    r4 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Parso dopahar 2 baje market jake doodh lena", "reference_datetime": ref_ist},
    )
    assert r4.status_code == 200
    j4 = r4.json()
    assert j4["remind_at"].startswith("2026-12-06T08:30:00")  # 14:00 IST == 08:30 UTC
    assert j4["location_reference"] == "market"
    assert j4["category"] == "errand"

    # 5. Hinglish monthly recurring ("Har mahine ki 5 tarikh ko raat 9 baje bijli bill bharna")
    r5 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Har mahine ki 5 tarikh ko raat 9 baje bijli bill bharna", "reference_datetime": ref_ist},
    )
    assert r5.status_code == 200
    j5 = r5.json()
    assert j5["remind_at"].startswith("2026-12-05T15:30:00")  # 21:00 IST == 15:30 UTC
    assert j5["recurrence"]["frequency"] == "monthly"
    assert j5["recurrence"]["day_of_month"] == 5
    assert j5["category"] == "finance"

    # 6. Ambiguous Hinglish bare hour ("Kal 7 baje Rahul ko call karna") -> asks clarification
    r6 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Kal 7 baje Rahul ko call karna", "reference_datetime": ref_ist},
    )
    assert r6.status_code == 200
    assert r6.json()["remind_at"] is None
    assert r6.json()["needs_clarification"] is True
    assert "7:00" in (r6.json()["clarification_question"] or "")

    # 7. Unscheduled Hinglish without time ("Aaj market se sabzi leni hai") -> stays None
    r7 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Aaj market se sabzi leni hai", "reference_datetime": ref_ist},
    )
    assert r7.status_code == 200
    assert r7.json()["remind_at"] is None
    assert r7.json()["needs_clarification"] is False

    # 8. Devanagari Hindi ("कल सुबह 8 बजे दवाई लेनी है")
    r8 = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "कल सुबह 8 बजे दवाई लेनी है", "reference_datetime": ref_ist},
    )
    assert r8.status_code == 200
    assert r8.json()["remind_at"].startswith("2026-12-05T02:30:00")
    assert r8.json()["category"] == "health"

    # 9. Voice endpoint injects QUICK_REMINDER_STT_PROMPT + forwards reference_datetime
    captured_stt_kwargs = {}

    async def _mock_hinglish_stt(**kwargs):
        captured_stt_kwargs.update(kwargs)
        return types.SimpleNamespace(
            text="Aadhe ghante baad gas band karna hai",
            language="hi",
            duration=2.4,
        )

    monkeypatch.setattr(groq_service, "transcribe_audio", _mock_hinglish_stt)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    v1 = await client.post(
        "/api/v1/reminders/parse-audio",
        headers=h,
        data={"reference_datetime": ref_ist, "timezone_name": "Asia/Kolkata"},
        files={"file": ("hinglish.wav", wav_buf.getvalue(), "audio/wav")},
    )
    assert v1.status_code == 200
    assert captured_stt_kwargs.get("model") == "whisper-large-v3"
    assert captured_stt_kwargs.get("prompt") == QUICK_REMINDER_STT_PROMPT
    assert v1.json()["remind_at"].startswith("2026-12-04T05:00:00")  # 10:30 IST == 05:00 UTC

    # Phonetic Hinglish Whisper mishearing repairs & Urdu-script fallback (deterministic offline check)
    phonetic_cases = [
        ("Call subha aath budget mummy ko dawai deni hai", "2026-12-05T02:30:00"),  # Dec 5 08:00 IST
        ("Aaj sham sadhe chhe Rahul ko phone karna", "2026-12-04T13:00:00"),         # Dec 4 18:30 IST
        ("Dost ko badminton wapis karna hai. Kal yaad dilana. Shaaam ko 4 baje.", "2026-12-05T10:30:00"),  # Dec 5 16:00 IST (zero clarification)
        ("7 tarik ko dopehar teen bajay assignment submit karna", "2026-12-07T09:30:00"),  # Dec 7 15:00 IST
        ("کل صبح 8 بجے ممی کو دوائی دینی ہے", "2026-12-05T02:30:00"),             # Urdu script -> Dec 5 08:00 IST
    ]
    for txt, expected_utc in phonetic_cases:
        pr = await client.post(
            "/api/v1/reminders/parse",
            headers=h,
            json={"text": txt, "reference_datetime": ref_ist},
        )
        assert pr.status_code == 200
        assert pr.json()["remind_at"].startswith(expected_utc), (txt, pr.json())
        assert pr.json()["needs_clarification"] is False, (txt, pr.json())

    # STT model override fallback: if whisper-large-v3 fails, cleanly retries default STT model
    stt_models_tried = []

    async def _mock_stt_fallback(**kwargs):
        stt_models_tried.append(kwargs.get("model"))
        if kwargs.get("model") == "whisper-large-v3":
            raise RuntimeError("model-busy")
        return types.SimpleNamespace(text="Aaj shaam 6 baje milk lena", language="hi", duration=1.5)

    monkeypatch.setattr(groq_service, "transcribe_audio", _mock_stt_fallback)
    v_fb = await client.post(
        "/api/v1/reminders/parse-audio",
        headers=h,
        data={"reference_datetime": ref_ist, "timezone_name": "Asia/Kolkata"},
        files={"file": ("fb.wav", wav_buf.getvalue(), "audio/wav")},
    )
    assert v_fb.status_code == 200
    assert stt_models_tried[0] == "whisper-large-v3" and len(stt_models_tried) == 2
    assert v_fb.json()["remind_at"].startswith("2026-12-04T12:30:00")  # Dec 4 18:00 IST

    # 10. Explicit calendar date & multi-clause English ("I want to submit my assignment on 7th of December, remind me at 3:00 p.m.")
    en_dec = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={
            "text": "I want to submit my assignment on 7th of December, remind me at 3:00 p.m.",
            "reference_datetime": ref_ist,
        },
    )
    assert en_dec.status_code == 200
    assert en_dec.json()["title"] == "Submit my assignment"
    assert en_dec.json()["remind_at"].startswith("2026-12-07T09:30:00")  # Dec 7, 15:00 IST

    # 11. Hinglish explicit calendar date + deterministic English conversion
    hi_dec = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={
            "text": "Mujhe apna assignment 7 December ko submit karna hai, dopahar 3 baje yaad dilana",
            "reference_datetime": ref_ist,
        },
    )
    assert hi_dec.status_code == 200
    assert hi_dec.json()["remind_at"].startswith("2026-12-07T09:30:00")
    assert hi_dec.json()["english_transcript"] is not None

    # 12. LLM path regression: Groq null optional fields + Hinglish time cue MUST validate & convert to English
    async def _mock_chat(*args, **kwargs):
        return types.SimpleNamespace(
            executed_model="openai/gpt-oss-20b",
            content='{"title":"Submit my assignment","english_translation":"Remind me to submit my assignment on December 7 at 3:00 PM","notes":null,"category":"study","local_date":"2026-12-07","local_time_hhmm":"15:00","relative_offset_minutes":null,"recurrence_frequency":"none","recurrence_interval":null,"recurrence_days_of_week":null,"recurrence_day_of_month":null,"contact_reference":null,"location_reference":null,"detected_language":"hinglish","needs_clarification":false,"clarification_question":null}',
        )

    monkeypatch.setattr(model_router, "execute_chat", _mock_chat)
    llm_hi = await client.post(
        "/api/v1/reminders/parse",
        headers=h,
        json={"text": "Mujhe apna assignment 7 December ko submit karna hai, dopahar 3 baje yaad dilana", "reference_datetime": ref_ist},
    )
    assert llm_hi.status_code == 200
    jl = llm_hi.json()
    assert jl["title"] == "Submit my assignment"
    assert jl["english_transcript"] == "Remind me to submit my assignment on December 7 at 3:00 PM"
    assert jl["remind_at"].startswith("2026-12-07T09:30:00")
    assert jl["model_used"] == "openai/gpt-oss-20b"

    # 13. Whisper silence hallucination ("Thanks for watching.") returns 422 cleanly
    async def _mock_hallucination_stt(**kwargs):
        return types.SimpleNamespace(text="Thanks for watching.", language="en", duration=1.0)

    monkeypatch.setattr(groq_service, "transcribe_audio", _mock_hallucination_stt)
    v_empty = await client.post(
        "/api/v1/reminders/parse-audio",
        headers=h,
        files={"file": ("silence.wav", wav_buf.getvalue(), "audio/wav")},
    )
    assert v_empty.status_code == 422
