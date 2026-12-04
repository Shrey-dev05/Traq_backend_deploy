from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.productivity import ProductivityProfile
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.models.user import User, UserPreference
from app.schemas.schedule import (
    ConflictResolutionPlan,
    ConflictSlotCandidate,
    DisplacedTaskPlan,
    ScheduleBlockSchema,
    UnscheduledTaskDetail,
)
from app.services.availability_service import availability_engine


PRIORITY_ORDER = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}


def to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _mins_to_12h(mins: int) -> str:
    h24 = (mins // 60) % 24
    m = mins % 60
    period = "PM" if h24 >= 12 else "AM"
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    return f"{h12:02d}:{m:02d} {period}"


def _ceil_15(mins: int) -> int:
    return ((mins + 14) // 15) * 15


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


def _day_label(target_d: date, anchor_d: date) -> str:
    diff = (target_d - anchor_d).days
    if diff == 0:
        return "Today"
    if diff == 1:
        return "Tomorrow"
    return target_d.strftime("%a, %b %d")


@dataclass
class ConflictResolutionOutcome:
    requires_user_choice: bool
    preserved_blocks: List[ScheduleBlock]
    rescheduled_blocks_data: List[Dict[str, Any]]
    unplaced_displaced_tasks: List[UnscheduledTaskDetail]
    unplaced_task_ids: List[str]
    plan: Optional[ConflictResolutionPlan]


class ConflictResolutionService:
    """
    Intelligent conflict detection and automatic/interactive rescheduling for
    overlapping TASK_SESSION blocks. Never deletes or silently drops displaced tasks.
    """

    async def resolve_conflicts(
        self,
        db: AsyncSession,
        user: User,
        new_blocks_data: List[Dict[str, Any]],
        prev_sched: Optional[Schedule],
        active_preserved_task_ids: Set[str],
        replace_existing_for_task: bool,
        anchor_date: date,
        conflict_strategy: Literal["auto_reschedule", "smart_check"] = "auto_reschedule",
        current_time_hhmm: Optional[str] = None,
        reschedule_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> ConflictResolutionOutcome:
        new_task_set = {b["task_id"] for b in new_blocks_data}

        def _overlapping_new_block(st: datetime, en: datetime) -> Optional[Dict[str, Any]]:
            st_u = to_utc(st)
            en_u = to_utc(en)
            for nb in new_blocks_data:
                if st_u < nb["end_at"] and en_u > nb["start_at"]:
                    return nb
            return None

        preserved_blocks: List[ScheduleBlock] = []
        displaced_entries: List[Tuple[ScheduleBlock, Dict[str, Any]]] = []

        if prev_sched:
            for blk in sorted(prev_sched.blocks, key=lambda b: b.start_at):
                if (
                    blk.block_type == "TASK_SESSION"
                    and blk.reference_id
                    and blk.reference_id not in active_preserved_task_ids
                ):
                    continue
                if replace_existing_for_task and blk.reference_id in new_task_set:
                    continue

                collider = _overlapping_new_block(blk.start_at, blk.end_at)
                if collider is not None:
                    if blk.is_locked or blk.block_type in ("COMMITMENT", "ROUTINE", "PROTECTED_SLEEP", "BUFFER"):
                        preserved_blocks.append(blk)
                    elif blk.block_type == "TASK_SESSION" and blk.reference_id:
                        displaced_entries.append((blk, collider))
                    continue

                preserved_blocks.append(blk)

        if not displaced_entries:
            return ConflictResolutionOutcome(
                requires_user_choice=False,
                preserved_blocks=preserved_blocks,
                rescheduled_blocks_data=[],
                unplaced_displaced_tasks=[],
                unplaced_task_ids=[],
                plan=None,
            )

        # Load task metadata for all displaced + incoming tasks
        involved_task_ids = list(
            {blk.reference_id for blk, _ in displaced_entries if blk.reference_id} | new_task_set
        )
        task_rows_res = await db.execute(
            select(Task).where(Task.user_id == user.id, Task.id.in_(involved_task_ids))
        )
        tasks_map: Dict[str, Task] = {t.id: t for t in task_rows_res.scalars().all()}

        # Load preferences and productivity profile
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        min_break = prefs.min_break_between_tasks if prefs else 15
        max_daily_focus = prefs.max_daily_focus_minutes if prefs else 360
        autonomy_tier = (prefs.autonomy_tier if prefs else "APPROVAL_REQUIRED") or "APPROVAL_REQUIRED"
        sunday_recovery_enabled = prefs.sunday_recovery_enabled if prefs else True

        backlog_res = await db.execute(
            select(TaskBacklog.task_id).where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.eligible_for_sunday.is_(True),
                TaskBacklog.is_archived.is_(False),
            )
        )
        backlog_ids = {row[0] for row in backlog_res.all()} if sunday_recovery_enabled else set()

        prof_res = await db.execute(
            select(ProductivityProfile).where(ProductivityProfile.user_id == user.id)
        )
        profile = prof_res.scalar_one_or_none()
        focus_windows: List[Tuple[int, int]] = []
        if profile and profile.focus_windows:
            for fw in profile.focus_windows:
                fs = availability_engine.time_to_minutes(fw.get("start", ""))
                fe = availability_engine.time_to_minutes(fw.get("end", ""))
                if fe > fs:
                    focus_windows.append((fs, fe))
        if not focus_windows:
            ps = availability_engine.time_to_minutes(profile.energy_peak_start) if profile else 540
            pe = availability_engine.time_to_minutes(profile.energy_peak_end) if profile else 1020
            if pe <= ps:
                pe = max(ps + 120, 1020)
            focus_windows = [(ps, pe)]

        horizon_days = 5
        horizon_dates = [anchor_date + timedelta(days=offset) for offset in range(horizon_days)]

        # Collect existing occupied intervals per day from preserved blocks + incoming blocks
        busy_strict: Dict[date, List[Tuple[int, int]]] = {d: [] for d in horizon_dates}
        busy_exact: Dict[date, List[Tuple[int, int]]] = {d: [] for d in horizon_dates}
        used_focus_by_day: Dict[date, int] = {d: 0 for d in horizon_dates}

        def _register_busy(s_dt: datetime, e_dt: datetime, is_task_focus: bool) -> None:
            s_u = to_utc(s_dt)
            e_u = to_utc(e_dt)
            for cand_d in horizon_dates:
                d_s = datetime.combine(cand_d, time.min, tzinfo=timezone.utc)
                d_e = d_s + timedelta(days=1)
                if s_u < d_e and e_u > d_s:
                    s_min = max(0, int((max(s_u, d_s) - d_s).total_seconds() // 60))
                    e_min = min(1440, int((min(e_u, d_e) - d_s).total_seconds() // 60))
                    if e_min > s_min:
                        busy_strict[cand_d].append((max(0, s_min - min_break), min(1440, e_min + min_break)))
                        busy_exact[cand_d].append((s_min, e_min))
                        if is_task_focus:
                            used_focus_by_day[cand_d] += (e_min - s_min)

        for pb in preserved_blocks:
            _register_busy(pb.start_at, pb.end_at, pb.block_type == "TASK_SESSION")
        for nb in new_blocks_data:
            _register_busy(nb["start_at"], nb["end_at"], True)

        floor_anchor = 0
        if current_time_hhmm and anchor_date == date.today():
            floor_anchor = min(1440, _ceil_15(availability_engine.time_to_minutes(current_time_hhmm)))

        raw_free_by_day: Dict[date, List[Tuple[int, int]]] = {}
        range_avail = await availability_engine.calculate_range_availability(
            db=db, user=user, start_date=horizon_dates[0], end_date=horizon_dates[-1]
        )
        for cap in range_avail.days:
            d = cap.target_date
            day_wins: List[Tuple[int, int]] = []
            floor_d = floor_anchor if d == anchor_date else 0
            for iv in cap.free_intervals:
                s = iv.start_at.hour * 60 + iv.start_at.minute
                e = iv.end_at.hour * 60 + iv.end_at.minute
                if e <= s:
                    e = 1440
                s = max(s, floor_d)
                if e - s >= 15:
                    day_wins.append((s, e))
            raw_free_by_day[d] = day_wins

        def _get_open_windows(d: date, with_break_pad: bool) -> List[Tuple[int, int]]:
            wins = list(raw_free_by_day.get(d, []))
            intervals = busy_strict.get(d, []) if with_break_pad else busy_exact.get(d, [])
            for bs, be in intervals:
                wins = _subtract_interval(wins, bs, be)
            wins.sort(key=lambda w: w[0])
            return wins

        # Sort displaced tasks so highest priority & earliest deadline pick open slots first
        def _sort_key(entry: Tuple[ScheduleBlock, Dict[str, Any]]) -> Tuple[int, datetime, int]:
            blk, _ = entry
            t_obj = tasks_map.get(blk.reference_id or "")
            prio = PRIORITY_ORDER.get(t_obj.priority if t_obj else "P3", 2)
            dl = to_utc(t_obj.deadline) if (t_obj and t_obj.deadline) else datetime.max.replace(tzinfo=timezone.utc)
            dur_m = max(15, int((to_utc(blk.end_at) - to_utc(blk.start_at)).total_seconds() // 60))
            return (prio, dl, -dur_m)

        displaced_entries.sort(key=_sort_key)

        overrides = reschedule_overrides or {}
        displaced_plans: List[DisplacedTaskPlan] = []
        rescheduled_blocks_data: List[Dict[str, Any]] = []
        unplaced_details: List[UnscheduledTaskDetail] = []
        unplaced_task_ids: List[str] = []
        any_requires_choice = False

        for blk, collider in displaced_entries:
            task_id = blk.reference_id or ""
            task_obj = tasks_map.get(task_id)
            title = task_obj.title if task_obj else blk.title
            prio = task_obj.priority if task_obj else "P3"
            pref_win = (task_obj.preferred_window if task_obj else None) or "any"
            deadline = to_utc(task_obj.deadline) if (task_obj and task_obj.deadline) else None
            orig_s = to_utc(blk.start_at)
            orig_e = to_utc(blk.end_at)
            dur = max(15, int((orig_e - orig_s).total_seconds() // 60))
            orig_min = orig_s.hour * 60 + orig_s.minute
            orig_time_12h = f"{_mins_to_12h(orig_min)} – {_mins_to_12h(orig_min + dur)}"

            inc_task = tasks_map.get(collider["task_id"])
            inc_prio = inc_task.priority if inc_task else "P2"

            # Check explicit user override first
            user_override = overrides.get(task_id)
            if user_override and user_override.get("keep_unscheduled"):
                unplaced_task_ids.append(task_id)
                unplaced_details.append(
                    UnscheduledTaskDetail(
                        task_id=task_id,
                        title=title,
                        estimated_duration=dur,
                        priority=prio,
                        reason="Kept in Tasks queue per user preference after schedule conflict.",
                        suggested_action="Pick a preferred time or run Plan My Day later.",
                    )
                )
                displaced_plans.append(
                    DisplacedTaskPlan(
                        task_id=task_id,
                        task_title=title,
                        priority=prio,
                        duration_minutes=dur,
                        deadline=deadline,
                        original_start_at=orig_s,
                        original_end_at=orig_e,
                        original_time_12h=orig_time_12h,
                        overlapping_with_title=collider["title"],
                        confidence="none",
                        resolution_mode="no_slot_found",
                        recommended_slot=None,
                        alternative_slots=[],
                        chosen_slot=None,
                        question=f'"{title}" preserved in your Tasks queue.',
                    )
                )
                continue

            if user_override and user_override.get("start_at") and user_override.get("end_at"):
                ov_s = to_utc(user_override["start_at"])
                ov_e = to_utc(user_override["end_at"])
                ov_min = ov_s.hour * 60 + ov_s.minute
                ov_end_min = ov_min + max(15, int((ov_e - ov_s).total_seconds() // 60))
                chosen_cand = ConflictSlotCandidate(
                    target_date=ov_s.date().isoformat(),
                    start_at=ov_s,
                    end_at=ov_e,
                    start_time_12h=_mins_to_12h(ov_min),
                    end_time_12h=_mins_to_12h(ov_end_min),
                    label=f"{_day_label(ov_s.date(), anchor_date)} • {_mins_to_12h(ov_min)} – {_mins_to_12h(ov_end_min)}",
                    score=1000.0,
                    reason="Selected by you.",
                )
                _register_busy(ov_s, ov_e, True)
                rescheduled_blocks_data.append(
                    {
                        "task_id": task_id,
                        "title": title,
                        "start_at": ov_s,
                        "end_at": ov_e,
                        "moved_from_12h": orig_time_12h,
                        "moved_to_label": chosen_cand.label,
                    }
                )
                displaced_plans.append(
                    DisplacedTaskPlan(
                        task_id=task_id,
                        task_title=title,
                        priority=prio,
                        duration_minutes=dur,
                        deadline=deadline,
                        original_start_at=orig_s,
                        original_end_at=orig_e,
                        original_time_12h=orig_time_12h,
                        overlapping_with_title=collider["title"],
                        confidence="high",
                        resolution_mode="auto_rescheduled",
                        recommended_slot=chosen_cand,
                        alternative_slots=[chosen_cand],
                        chosen_slot=chosen_cand,
                    )
                )
                continue

            # Enumerate and score valid candidate slots across the 5-day horizon
            scored_candidates: List[ConflictSlotCandidate] = []
            seen_keys: Set[Tuple[date, int]] = set()

            for pad_mode, pad_penalty in ((True, 0.0), (False, -90.0)):
                if scored_candidates and not pad_mode:
                    # Only include zero-break adjacent slots as backup if padded slots are scarce (< 2)
                    if len(scored_candidates) >= 2:
                        break
                for cand_d in horizon_dates:
                    is_sunday_eligible = bool(task_obj and (task_obj.id in backlog_ids or task_obj.status == "partially_completed"))
                    if cand_d.weekday() == 6 and not is_sunday_eligible:
                        continue
                    if deadline is not None and cand_d > deadline.date():
                        break
                    day_wins = _get_open_windows(cand_d, with_break_pad=pad_mode)
                    day_diff = (cand_d - orig_s.date()).days
                    used_focus = used_focus_by_day.get(cand_d, 0)
                    focus_cap_penalty = -160.0 if (max_daily_focus > 0 and used_focus + dur > max_daily_focus) else 0.0

                    for ws, we in day_wins:
                        if we - ws < dur:
                            continue
                        start_points: List[int] = [ws]
                        snapped = _ceil_15(ws)
                        if snapped + dur <= we and snapped not in start_points:
                            start_points.append(snapped)
                        # Sample 30-min aligned options & preferred window starts inside long open blocks
                        for marker in (540, 720, 840, 960, 1020, 1140):
                            if ws <= marker and marker + dur <= we and marker not in start_points:
                                start_points.append(marker)
                        for fs, _fe in focus_windows:
                            if ws <= fs and fs + dur <= we and fs not in start_points:
                                start_points.append(fs)

                        for cand_start in start_points:
                            if (cand_d, cand_start) in seen_keys:
                                continue
                            seen_keys.add((cand_d, cand_start))
                            cand_end = cand_start + dur

                            cand_s_dt = datetime(
                                cand_d.year,
                                cand_d.month,
                                cand_d.day,
                                (cand_start // 60) % 24,
                                cand_start % 60,
                                tzinfo=timezone.utc,
                            )
                            cand_e_dt = cand_s_dt + timedelta(minutes=dur)

                            # Strict H6 deadline satisfaction: never suggest or place past deadline
                            if deadline is not None and cand_e_dt > deadline:
                                continue

                            score = 0.0
                            reasons: List[str] = []

                            if cand_d == orig_s.date():
                                score += 900.0
                                reasons.append("same day")
                            else:
                                score -= max(0, day_diff) * 220.0
                                reasons.append(f"{_day_label(cand_d, anchor_date).lower()}")

                            # Focus window & energy alignment
                            in_focus = any(cand_start >= fs and cand_end <= fe for fs, fe in focus_windows)
                            partial_focus = any(cand_start < fe and cand_end > fs for fs, fe in focus_windows)
                            if in_focus:
                                score += 520.0
                                reasons.append("inside focus window")
                            elif partial_focus:
                                score += 220.0

                            # Preferred window match
                            if (
                                (pref_win == "morning" and cand_start < 720)
                                or (pref_win == "afternoon" and 720 <= cand_start < 1020)
                                or (pref_win == "evening" and cand_start >= 1020)
                            ):
                                score += 260.0
                                reasons.append(f"matches {pref_win} preference")

                            # Deadline adherence
                            if deadline is not None:
                                if cand_e_dt <= deadline:
                                    score += 480.0
                                    reasons.append("before deadline")
                                else:
                                    score -= 1500.0
                                    reasons.append("after deadline")

                            # Priority & minimal disruption distance from original time
                            if cand_d == orig_s.date():
                                dist_hours = abs(cand_start - orig_min) / 60.0
                                score -= dist_hours * 35.0
                            else:
                                score -= (cand_start / 60.0) * 15.0

                            if prio in ("P1", "P2"):
                                score += 80.0

                            score += pad_penalty + focus_cap_penalty
                            s12 = _mins_to_12h(cand_start)
                            e12 = _mins_to_12h(cand_end)
                            day_lbl = _day_label(cand_d, anchor_date)
                            reason_str = (
                                f"Best open fit ({', '.join(reasons[:2])})"
                                if reasons
                                else "Fits cleanly around routines and existing commitments"
                            )
                            scored_candidates.append(
                                ConflictSlotCandidate(
                                    target_date=cand_d.isoformat(),
                                    start_at=cand_s_dt,
                                    end_at=cand_e_dt,
                                    start_time_12h=s12,
                                    end_time_12h=e12,
                                    label=f"{day_lbl} • {s12} – {e12}",
                                    score=round(score, 1),
                                    reason=reason_str,
                                )
                            )

            scored_candidates.sort(key=lambda c: (-c.score, c.start_at))

            # Pick up to 3 well-spaced distinct alternatives (at least 30m apart on same day)
            top_alts: List[ConflictSlotCandidate] = []
            for cand in scored_candidates:
                if any(
                    cand.target_date == ex.target_date
                    and abs((cand.start_at - ex.start_at).total_seconds()) < 1800
                    for ex in top_alts
                ):
                    continue
                top_alts.append(cand)
                if len(top_alts) >= 3:
                    break

            recommended = top_alts[0] if top_alts else None

            if recommended is None:
                confidence: Literal["high", "ambiguous", "none"] = "none"
            else:
                runner_up = top_alts[1] if len(top_alts) > 1 else None
                displaced_is_higher_or_equal = PRIORITY_ORDER.get(prio, 2) <= PRIORITY_ORDER.get(inc_prio, 2)
                close_tie = runner_up is not None and (recommended.score - runner_up.score) < 140.0
                pushed_next_day = recommended.start_at.date() != orig_s.date()
                if displaced_is_higher_or_equal or close_tie or pushed_next_day:
                    confidence = "ambiguous"
                else:
                    confidence = "high"

            needs_user = (
                conflict_strategy == "smart_check"
                and (autonomy_tier != "AUTONOMOUS" or confidence != "high")
            )
            if needs_user:
                any_requires_choice = True

            if recommended is not None:
                # Reserve the recommended slot across subsequent displaced tasks even in smart_check mode
                # so two displaced tasks never get identical colliding recommendations
                _register_busy(recommended.start_at, recommended.end_at, True)
                if not needs_user:
                    rescheduled_blocks_data.append(
                        {
                            "task_id": task_id,
                            "title": title,
                            "start_at": recommended.start_at,
                            "end_at": recommended.end_at,
                            "moved_from_12h": orig_time_12h,
                            "moved_to_label": recommended.label,
                        }
                    )
                mode: Literal["auto_rescheduled", "user_choice_required", "no_slot_found"] = (
                    "user_choice_required" if needs_user else "auto_rescheduled"
                )
                question = (
                    f'"{title}" ({dur}m, {prio}) overlaps with "{collider["title"]}". '
                    f"Best open slot is {recommended.label}. Where would you like to move it?"
                    if needs_user
                    else None
                )
            else:
                mode = "no_slot_found"
                if conflict_strategy == "smart_check":
                    any_requires_choice = True
                else:
                    unplaced_task_ids.append(task_id)
                    unplaced_details.append(
                        UnscheduledTaskDetail(
                            task_id=task_id,
                            title=title,
                            estimated_duration=dur,
                            priority=prio,
                            reason=f"No open {dur}m slot fit in the next {horizon_days} days around your commitments.",
                            suggested_action="Pick a custom time or run Plan My Day to rearrange blocks.",
                        )
                    )
                question = (
                    f'No open {dur}m slot was confidently found for "{title}" ({prio}). '
                    "When would you prefer to schedule it?"
                )

            displaced_plans.append(
                DisplacedTaskPlan(
                    task_id=task_id,
                    task_title=title,
                    priority=prio,
                    duration_minutes=dur,
                    deadline=deadline,
                    original_start_at=orig_s,
                    original_end_at=orig_e,
                    original_time_12h=orig_time_12h,
                    overlapping_with_title=collider["title"],
                    confidence=confidence,
                    resolution_mode=mode,
                    recommended_slot=recommended,
                    alternative_slots=top_alts,
                    chosen_slot=None if needs_user else recommended,
                    question=question,
                )
            )

        incoming_titles = ", ".join(b["title"] for b in new_blocks_data)
        displaced_names = ", ".join(dp.task_title for dp in displaced_plans)
        if any_requires_choice:
            explanation = (
                f'Scheduling "{incoming_titles}" overlaps with {displaced_names}. '
                "Choose where to move the displaced task(s) so nothing is lost."
            )
        elif rescheduled_blocks_data:
            moved_desc = "; ".join(
                f'"{rb["title"]}" moved to {rb["moved_to_label"]}'
                for rb in rescheduled_blocks_data
            )
            explanation = f"Automatically rescheduled displaced task(s) to avoid overlap: {moved_desc}."
        else:
            explanation = (
                f'"{displaced_names}" preserved in your Tasks queue because no automatic open slot fit.'
            )

        plan = ConflictResolutionPlan(
            has_conflicts=True,
            requires_user_choice=any_requires_choice,
            incoming_summary=incoming_titles,
            explanation=explanation,
            displaced_tasks=displaced_plans,
            rescheduled_blocks=[],
        )

        return ConflictResolutionOutcome(
            requires_user_choice=any_requires_choice,
            preserved_blocks=preserved_blocks,
            rescheduled_blocks_data=rescheduled_blocks_data,
            unplaced_displaced_tasks=unplaced_details,
            unplaced_task_ids=unplaced_task_ids,
            plan=plan,
        )


conflict_resolution_service = ConflictResolutionService()
