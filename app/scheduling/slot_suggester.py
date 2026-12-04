from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import json
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.ai.model_router import AIOperation, model_router
from app.models.productivity import ProductivityProfile
from app.models.routine import RoutineItem
from app.models.schedule import Schedule
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.models.user import User, UserPreference
from app.schemas.ai import SuggestedTaskSlot, TaskSlotSuggestResponse
from app.scheduling.constraints import extract_requested_time_window, extract_task_time_intent
from app.services.availability_service import availability_engine


PRIORITY_ORDER = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}


def _mins_to_hhmm(mins: int) -> str:
    h = (mins // 60) % 24
    m = mins % 60
    return f"{h:02d}:{m:02d}"


def _mins_to_12h(mins: int) -> str:
    h24 = (mins // 60) % 24
    m = mins % 60
    period = "PM" if h24 >= 12 else "AM"
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    return f"{h12:02d}:{m:02d} {period}"


def _format_duration_words(minutes: int) -> str:
    hrs = minutes // 60
    rem = minutes % 60
    parts: List[str] = []
    if hrs > 0:
        parts.append(f"{hrs} {'hour' if hrs == 1 else 'hours'}")
    if rem > 0:
        parts.append(f"{rem} {'minute' if rem == 1 else 'minutes'}")
    return " ".join(parts) if parts else "15 minutes"


def _subtract_interval(
    windows: List[Tuple[int, int]], block_start: int, block_end: int
) -> List[Tuple[int, int]]:
    updated: List[Tuple[int, int]] = []
    for s, e in windows:
        if block_end <= s or block_start >= e:
            updated.append((s, e))
            continue
        if block_start > s:
            updated.append((s, block_start))
        if block_end < e:
            updated.append((block_end, e))
    return updated


def _ceil_15(mins: int) -> int:
    return ((mins + 14) // 15) * 15


def _window_score(
    start_min: int,
    end_min: int,
    preferred_window: str,
    focus_windows: List[Tuple[int, int]],
) -> int:
    score = 0
    if preferred_window == "morning" and start_min < 720:
        score += 300
    elif preferred_window == "afternoon" and 720 <= start_min < 1020:
        score += 300
    elif preferred_window == "evening" and start_min >= 1020:
        score += 300

    # Strongly prioritize fitting inside ANY configured Focus Window
    best_focus_bonus = 0
    for peak_start, peak_end in focus_windows:
        if start_min >= peak_start and end_min <= peak_end:
            best_focus_bonus = max(best_focus_bonus, 800)
        elif start_min < peak_end and end_min > peak_start:
            best_focus_bonus = max(best_focus_bonus, 350)
    return score + best_focus_bonus


class TaskSlotSuggesterService:
    """
    Combines real AvailabilityEngine free windows (around sleep, daily routines,
    and confirmed blocks) with Groq AI reasoning to suggest concrete 12-hour time
    windows for one or multiple tasks.
    """

    async def suggest_slots(
        self,
        db: AsyncSession,
        user: User,
        task_ids: Optional[List[str]] = None,
        target_date: Optional[date] = None,
        current_time_hhmm: Optional[str] = None,
        include_ai_reasoning: bool = False,
    ) -> TaskSlotSuggestResponse:
        today = target_date or date.today()
        horizon_days = 5
        horizon_dates = [today + timedelta(days=offset) for offset in range(horizon_days)]

        # Load preferences & productivity profile
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        min_break = prefs.min_break_between_tasks if prefs else 15
        max_daily_focus = prefs.max_daily_focus_minutes if prefs else 360
        sunday_recovery_enabled = prefs.sunday_recovery_enabled if prefs else True

        prof_res = await db.execute(
            select(ProductivityProfile).where(ProductivityProfile.user_id == user.id)
        )
        profile = prof_res.scalar_one_or_none()
        focus_windows: List[Tuple[int, int]] = []
        if profile and profile.focus_windows:
            for blk in profile.focus_windows:
                fs = availability_engine.time_to_minutes(blk.get("start", ""))
                fe = availability_engine.time_to_minutes(blk.get("end", ""))
                if fe > fs:
                    focus_windows.append((fs, fe))
        if not focus_windows:
            peak_start = availability_engine.time_to_minutes(profile.energy_peak_start) if profile else 540
            peak_end = availability_engine.time_to_minutes(profile.energy_peak_end) if profile else 1020
            if peak_end <= peak_start:
                peak_end = max(peak_start + 120, 1020)
            focus_windows = [(peak_start, peak_end)]
        peak_start, peak_end = focus_windows[0]

        # Load all active tasks so zombie blocks for deleted/completed tasks are ignored
        active_res = await db.execute(
            select(Task.id).where(
                Task.user_id == user.id,
                Task.status.in_(["inbox", "partially_completed", "scheduled", "in_progress"]),
            )
        )
        active_task_ids = {row[0] for row in active_res.all()}

        # Load candidate tasks
        if task_ids:
            tasks_res = await db.execute(
                select(Task).where(Task.user_id == user.id, Task.id.in_(task_ids))
            )
            tasks = list(tasks_res.scalars().all())
        else:
            tasks_res = await db.execute(
                select(Task).where(
                    Task.user_id == user.id,
                    Task.status.in_(["inbox", "partially_completed", "scheduled", "in_progress"]),
                )
            )
            tasks = list(tasks_res.scalars().all())

        backlog_res = await db.execute(
            select(TaskBacklog.task_id).where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.eligible_for_sunday.is_(True),
                TaskBacklog.is_archived.is_(False),
            )
        )
        backlog_ids = {row[0] for row in backlog_res.all()} if sunday_recovery_enabled else set()

        # Load already confirmed schedule blocks so suggested tasks don't overlap them
        sched_res = await db.execute(
            select(Schedule)
            .options(selectinload(Schedule.blocks))
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.created_at.desc())
            .limit(1)
        )
        confirmed_sched = sched_res.scalar_one_or_none()
        confirmed_task_ids = set()
        placed_end_by_task: Dict[str, datetime] = {}
        busy_by_day: Dict[date, List[Tuple[int, int]]] = {d: [] for d in horizon_dates}
        used_focus_by_day: Dict[date, int] = {d: 0 for d in horizon_dates}

        if confirmed_sched:
            for blk in confirmed_sched.blocks:
                if blk.block_type == "TASK_SESSION" and blk.reference_id and blk.reference_id not in active_task_ids:
                    continue
                blk_start_dt = blk.start_at if blk.start_at.tzinfo else blk.start_at.replace(tzinfo=timezone.utc)
                blk_end_dt = blk.end_at if blk.end_at.tzinfo else blk.end_at.replace(tzinfo=timezone.utc)
                if blk.block_type == "TASK_SESSION" and blk.reference_id:
                    confirmed_task_ids.add(blk.reference_id)
                    prev_end = placed_end_by_task.get(blk.reference_id)
                    if prev_end is None or blk_end_dt > prev_end:
                        placed_end_by_task[blk.reference_id] = blk_end_dt
                for cand_d in horizon_dates:
                    d_s = datetime.combine(cand_d, time.min, tzinfo=timezone.utc)
                    d_e = d_s + timedelta(days=1)
                    if blk_start_dt < d_e and blk_end_dt > d_s:
                        s_min = max(0, int((max(blk_start_dt, d_s) - d_s).total_seconds() // 60))
                        e_min = min(1440, int((min(blk_end_dt, d_e) - d_s).total_seconds() // 60))
                        if e_min > s_min:
                            busy_by_day[cand_d].append((max(0, s_min - min_break), min(1440, e_min + min_break)))
                            if blk.block_type == "TASK_SESSION":
                                used_focus_by_day[cand_d] += (e_min - s_min)

        # If caller didn't pass explicit task_ids, prefer tasks not already placed on schedule
        if not task_ids:
            unscheduled_only = [t for t in tasks if t.id not in confirmed_task_ids]
            if unscheduled_only:
                tasks = unscheduled_only

        if not tasks:
            return TaskSlotSuggestResponse(
                target_date=today.isoformat(),
                suggestions=[],
                unplaced_tasks=[],
                ai_summary="All active tasks are already scheduled.",
                model_used="deterministic",
            )

        floor_today = 0
        if current_time_hhmm:
            now_mins = availability_engine.time_to_minutes(current_time_hhmm)
            floor_today = min(1440, _ceil_15(now_mins))

        now_ref_dt = datetime.combine(today, time.min, tzinfo=timezone.utc) + timedelta(minutes=floor_today)
        batch_ids = {t.id for t in tasks}
        task_by_id = {t.id: t for t in tasks}

        def _dep_depth(tid: str, seen: Optional[set] = None) -> int:
            seen = seen or set()
            if tid in seen or tid not in task_by_id:
                return 0
            nxt = seen | {tid}
            deps = [d for d in (task_by_id[tid].dependencies or []) if d in batch_ids]
            return (1 + max((_dep_depth(d, nxt) for d in deps), default=-1)) if deps else 0

        task_intents: Dict[str, Tuple[str, Optional[int], Optional[int]]] = {}
        for t in tasks:
            mode, i_s, i_e = extract_task_time_intent(t.description, t.title)
            if mode == "none":
                fallback_req = extract_requested_time_window(t.description)
                if fallback_req is not None:
                    mode = "fixed"
                    i_s, i_e = fallback_req
            task_intents[t.id] = (mode, i_s, i_e)

        def _task_sort_key(t: Task) -> Tuple[int, int, int, int, float, float, str]:
            mode, i_s, i_e = task_intents[t.id]
            mode_rank = 0 if mode == "fixed" else (1 if mode == "window" else 2)
            dur_est = (
                max(15, i_e - i_s)
                if (mode == "fixed" and i_s is not None and i_e is not None)
                else max(15, int(t.remaining_effort or t.estimated_duration or 30))
            )
            dl_dt = t.deadline
            if dl_dt is not None and dl_dt.tzinfo is None:
                dl_dt = dl_dt.replace(tzinfo=timezone.utc)
            if dl_dt is not None:
                slack_min = (dl_dt - now_ref_dt).total_seconds() / 60.0 - dur_est
                urgent_bucket = 0 if slack_min <= 240 else 1
                dl_ts = dl_dt.timestamp()
            else:
                slack_min = 10**9
                urgent_bucket = 2
                dl_ts = 10**12
            created_ts = float(t.created_at.timestamp()) if getattr(t, "created_at", None) else 0.0
            return (
                _dep_depth(t.id),
                mode_rank,
                urgent_bucket,
                PRIORITY_ORDER.get(t.priority, 2),
                slack_min,
                dl_ts,
                f"{created_ts:020.6f}:{t.id}",
            )

        # Place prerequisite-ready & explicit/urgent tasks first deterministically
        tasks.sort(key=_task_sort_key)

        def build_windows(cap_day, extra_busy: List[Tuple[int, int]], floor_min: int) -> List[Tuple[int, int]]:
            wins: List[Tuple[int, int]] = []
            for iv in cap_day.free_intervals:
                s = iv.start_at.hour * 60 + iv.start_at.minute
                e = iv.end_at.hour * 60 + iv.end_at.minute
                if e <= s:
                    e = 1440
                s = max(s, floor_min)
                if e - s >= 15:
                    wins.append((s, e))
            for bs, be in extra_busy:
                wins = _subtract_interval(wins, bs, be)
            wins.sort(key=lambda w: w[0])
            return wins

        range_avail = await availability_engine.calculate_range_availability(
            db=db, user=user, start_date=horizon_dates[0], end_date=horizon_dates[-1]
        )
        cap_by_day = {d.target_date: d for d in range_avail.days}
        cap_today = cap_by_day[today]
        windows_today_full = build_windows(cap_today, busy_by_day[today], 0)
        windows_by_day: Dict[date, List[Tuple[int, int]]] = {
            today: build_windows(cap_today, busy_by_day[today], floor_today)
        }

        async def _get_day_windows(d: date) -> List[Tuple[int, int]]:
            if d not in windows_by_day:
                cap_d = cap_by_day.get(d) or await availability_engine.calculate_day_capacity(db=db, user=user, target_date=d)
                windows_by_day[d] = build_windows(cap_d, busy_by_day.get(d, []), 0)
            return windows_by_day[d]

        suggestions: List[SuggestedTaskSlot] = []
        unplaced: List[Dict[str, Any]] = []
        failed_task_ids: set[str] = set()

        for t in tasks:
            intent_mode, int_s, int_e = task_intents[t.id]
            dur = (
                max(15, int_e - int_s)
                if (intent_mode == "fixed" and int_s is not None and int_e is not None)
                else max(15, int(t.remaining_effort or t.estimated_duration or 30))
            )

            dl_utc = t.deadline
            if dl_utc is not None and dl_utc.tzinfo is None:
                dl_utc = dl_utc.replace(tzinfo=timezone.utc)

            # Enforce dependency order strictly against confirmed blocks and earlier suggestions
            dep_min_start_dt: Optional[datetime] = None
            dep_blocked_reason: Optional[str] = None
            for dep_id in (t.dependencies or []):
                if dep_id in failed_task_ids:
                    dep_blocked_reason = "Prerequisite task could not fit within available capacity/deadline."
                    break
                if dep_id in placed_end_by_task:
                    req_dt = placed_end_by_task[dep_id] + timedelta(minutes=min_break)
                    if dep_min_start_dt is None or req_dt > dep_min_start_dt:
                        dep_min_start_dt = req_dt
                elif dep_id in active_task_ids:
                    dep_blocked_reason = "Prerequisite task must be scheduled first."
                    break

            if dep_blocked_reason is not None:
                failed_task_ids.add(t.id)
                unplaced.append(
                    {
                        "task_id": t.id,
                        "task_title": t.title,
                        "duration_minutes": dur,
                        "reason": dep_blocked_reason,
                    }
                )
                continue

            chosen: Optional[Tuple[int, int, date, bool]] = None  # (start, end, target_d, fits_today)
            matched_requested = False
            matched_window = False
            missed_requested_note = False
            req_win = (int_s, int_e) if (intent_mode == "fixed" and int_s is not None and int_e is not None) else None

            def _fits_deadline_and_deps(cand_d: date, cs_min: int, ce_min: int) -> bool:
                c_start_dt = datetime.combine(cand_d, time.min, tzinfo=timezone.utc) + timedelta(minutes=cs_min)
                c_end_dt = datetime.combine(cand_d, time.min, tzinfo=timezone.utc) + timedelta(minutes=ce_min)
                if dep_min_start_dt is not None and c_start_dt < dep_min_start_dt:
                    return False
                if dl_utc is not None and c_end_dt > dl_utc:
                    return False
                return True

            if intent_mode == "fixed" and req_win is not None:
                req_s, req_e = req_win
                if (
                    any(ws <= req_s and req_e <= we for ws, we in windows_today_full)
                    and req_e > floor_today
                    and _fits_deadline_and_deps(today, req_s, req_e)
                ):
                    chosen = (req_s, req_e, today, True)
                    matched_requested = True
                else:
                    missed_requested_note = True

            if chosen is None:
                pref = t.preferred_window or "any"
                for cand_date in horizon_dates:
                    if cand_date.weekday() == 6 and not (t.id in backlog_ids or t.status == "partially_completed"):
                        continue
                    if dep_min_start_dt is not None and cand_date < dep_min_start_dt.date():
                        continue
                    if dl_utc is not None and cand_date > dl_utc.date():
                        break
                    used_focus = used_focus_by_day.get(cand_date, 0)
                    if max_daily_focus > 0 and used_focus + dur > max_daily_focus:
                        continue
                    day_wins = await _get_day_windows(cand_date)
                    best_score = -10**9
                    for ws, we in day_wins:
                        ws_eff, we_eff = ws, we
                        if intent_mode == "window" and int_s is not None and int_e is not None:
                            ws_eff = max(ws_eff, int_s)
                            we_eff = min(we_eff, int_e)
                        if dep_min_start_dt is not None and cand_date == dep_min_start_dt.date():
                            dep_m = dep_min_start_dt.hour * 60 + dep_min_start_dt.minute
                            ws_eff = max(ws_eff, _ceil_15(dep_m))
                        if we_eff - ws_eff < dur:
                            continue
                        snapped = _ceil_15(ws_eff) if _ceil_15(ws_eff) + dur <= we_eff else ws_eff
                        candidates = [snapped]
                        if pref == "afternoon" and snapped < 720 and 720 + dur <= we_eff:
                            candidates.append(720)
                        elif pref == "evening" and snapped < 1020 and 1020 + dur <= we_eff:
                            candidates.append(1020)
                        for fs, fe in focus_windows:
                            if snapped < fs and fs + dur <= we_eff:
                                candidates.append(fs)
                        for cand_start in candidates:
                            cand_end = cand_start + dur
                            if cand_end > we_eff or not _fits_deadline_and_deps(cand_date, cand_start, cand_end):
                                continue
                            # Flush-start anti-fragmentation bonus (+80) keeps open intervals intact
                            flush_bonus = 80 if cand_start == snapped else 0
                            sc = _window_score(cand_start, cand_end, pref, focus_windows) + flush_bonus - cand_start // 60
                            if sc > best_score:
                                best_score = sc
                                chosen = (cand_start, cand_end, cand_date, cand_date == today)
                                if intent_mode == "window" and cand_date == today:
                                    matched_window = True
                    if chosen is not None:
                        break

            if chosen is None:
                failed_task_ids.add(t.id)
                reason_msg = (
                    f"Needs {_format_duration_words(dur)} free before its deadline without overlapping existing commitments."
                    if dl_utc is not None
                    else f"Needs {_format_duration_words(dur)} free continuously within your daily focus cap over the next {horizon_days} days."
                )
                unplaced.append(
                    {
                        "task_id": t.id,
                        "task_title": t.title,
                        "duration_minutes": dur,
                        "reason": reason_msg,
                    }
                )
                continue

            cs, ce, chosen_d, fits_today = chosen
            placed_end_by_task[t.id] = datetime.combine(chosen_d, time.min, tzinfo=timezone.utc) + timedelta(minutes=ce)
            used_focus_by_day[chosen_d] = used_focus_by_day.get(chosen_d, 0) + dur
            windows_by_day[chosen_d] = _subtract_interval(
                windows_by_day[chosen_d], max(0, cs - min_break), min(1440, ce + min_break)
            )
            if chosen_d == today:
                windows_today_full = _subtract_interval(
                    windows_today_full, max(0, cs - min_break), min(1440, ce + min_break)
                )

            start_hhmm = _mins_to_hhmm(cs)
            end_hhmm = _mins_to_hhmm(ce)
            start_12h = _mins_to_12h(cs)
            end_12h = _mins_to_12h(ce)
            dur_words = _format_duration_words(dur)
            day_diff = (chosen_d - today).days
            when_word = "today" if day_diff == 0 else ("tomorrow" if day_diff == 1 else f"on {chosen_d.strftime('%A')}")
            matched_focus_win = next(
                ((fs, fe) for fs, fe in focus_windows if cs >= fs and ce <= fe),
                None,
            )
            in_focus_win = matched_focus_win is not None

            if matched_requested:
                base_text = f'"{t.title}" matches your requested slot {start_12h} – {end_12h} {when_word}.'
                base_reason = "Preserves your explicit clock window while staying clear of routines."
            elif matched_window and int_s is not None and int_e is not None:
                base_text = f'"{t.title}" was placed at {start_12h} – {end_12h} {when_word} ({dur_words}).'
                base_reason = f"Selected a {dur_words} slot inside your requested {_mins_to_12h(int_s)} – {_mins_to_12h(int_e)} window."
            elif missed_requested_note and req_win is not None:
                base_text = f'"{t.title}" was placed at {start_12h} – {end_12h} {when_word} ({dur_words}).'
                base_reason = f"Requested {_mins_to_12h(req_win[0])} – {_mins_to_12h(req_win[1])} conflicted with existing commitments or elapsed time, so the nearest open slot was selected."
            elif in_focus_win and matched_focus_win is not None:
                base_text = f'"{t.title}" fits inside your {when_word} focus window ({start_12h} – {end_12h}, {dur_words}).'
                base_reason = f"Matches your Focus Window ({_mins_to_12h(matched_focus_win[0])} – {_mins_to_12h(matched_focus_win[1])}) and available working hours."
            else:
                base_text = f'"{t.title}" can be done between {start_12h} to {end_12h} {when_word} (takes {dur_words}).'
                base_reason = (
                    f"Fits cleanly inside your open working hours {when_word} with breaks around your daily routines."
                )

            suggestions.append(
                SuggestedTaskSlot(
                    task_id=t.id,
                    task_title=t.title,
                    priority=t.priority,
                    duration_minutes=dur,
                    target_date=chosen_d.isoformat(),
                    start_time_hhmm=start_hhmm,
                    end_time_hhmm=end_hhmm,
                    start_time_12h=start_12h,
                    end_time_12h=end_12h,
                    start_at_iso=f"{chosen_d.isoformat()}T{start_hhmm}:00Z",
                    end_at_iso=f"{chosen_d.isoformat()}T{end_hhmm}:00Z",
                    fits_today=fits_today,
                    suggestion_text=base_text,
                    reason=base_reason,
                )
            )

        model_used = "deterministic-slot-engine"
        ai_summary = (
            f"Found open { 'today' if any(s.fits_today for s in suggestions) else 'upcoming' } slots for "
            f"{len(suggestions)} task{'s' if len(suggestions) != 1 else ''}."
        )

        # Optional lightweight Groq AI wording enrichment (skipped in fast mode to avoid blocking UI loads)
        if suggestions and include_ai_reasoning:
            try:
                routine_res = await db.execute(select(RoutineItem).where(RoutineItem.user_id == user.id))
                routines_short = [
                    f"{r.name} ({availability_engine.time_to_minutes(r.start_time) // 60}:{availability_engine.time_to_minutes(r.start_time) % 60:02d})"
                    for r in routine_res.scalars().all()[:6]
                ]
                prompt_items = [
                    {
                        "task_id": s.task_id,
                        "task_title": s.task_title,
                        "duration": _format_duration_words(s.duration_minutes),
                        "window": f"{s.start_time_12h} to {s.end_time_12h}",
                        "day": s.target_date,
                        "priority": s.priority,
                    }
                    for s in suggestions[:8]
                ]
                routed = await model_router.execute_chat(
                    operation=AIOperation.SIMPLE_TASK_EXTRACTION,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You write brief, friendly daily planning suggestions. Output ONLY valid JSON: "
                                '{"ai_summary":"...","reasons":{"<task_id>":"short 1-sentence friendly reason"}}. '
                                "Always refer to the exact 12-hour AM/PM time window given."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"tasks": prompt_items, "routines": routines_short}
                            ),
                        },
                    ],
                    temperature=0.2,
                    max_completion_tokens=450,
                    response_format={"type": "json_object"},
                    user_id=user.id,
                )
                model_used = routed.executed_model
                import re as _re
                raw_text = (routed.content or "").strip()
                fence = _re.search(r"```(?:json)?\s*([\s\S]*?)```", raw_text, flags=_re.IGNORECASE)
                if fence:
                    raw_text = fence.group(1).strip()
                parsed = json.loads(raw_text or "{}")
                if isinstance(parsed.get("ai_summary"), str) and parsed["ai_summary"].strip():
                    ai_summary = parsed["ai_summary"].strip()
                reasons_map = parsed.get("reasons") or {}
                if isinstance(reasons_map, dict):
                    for s in suggestions:
                        custom_reason = reasons_map.get(s.task_id)
                        if isinstance(custom_reason, str) and custom_reason.strip():
                            s.reason = custom_reason.strip()
            except Exception:
                # Safe fallback: deterministic wording already populated above
                pass

        return TaskSlotSuggestResponse(
            target_date=today.isoformat(),
            suggestions=suggestions,
            unplaced_tasks=unplaced,
            ai_summary=ai_summary,
            model_used=model_used,
        )


task_slot_suggester = TaskSlotSuggesterService()
