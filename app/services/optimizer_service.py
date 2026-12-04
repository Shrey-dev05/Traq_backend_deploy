import asyncio
from datetime import date, datetime, time, timedelta, timezone
import json
from typing import Dict, List, Optional, Set, Tuple
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.concurrency import acquire_db_user_lock, user_schedule_locks
from app.core.config import settings
from app.models.productivity import ProductivityProfile
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.models.user import User, UserPreference
from app.productivity.prediction import productivity_predictor
from app.schemas.schedule import ScheduleProposalResponse
from app.scheduling.constraints import (
    FreeSlot,
    HardConstraintConfig,
    SchedulingTaskSpec,
    _clock_token_to_minutes,
    build_sleep_windows,
    classify_time_of_day,
    extract_requested_time_window,
    extract_task_time_intent,
    is_task_sunday_eligible,
)
from app.scheduling.optimizer import ortools_optimizer
from app.services.availability_service import availability_engine
from app.services.schedule_validator import schedule_validator


class SchedulingOptimizer:
    """
    Deterministic Constraint Scheduling Optimizer powered by Google OR-Tools CP-SAT.
    Receives validated task attributes, computes availability intervals, runs CP-SAT
    with hard constraints (H1-H7) and soft objectives, and verifies outputs via the
    independent ScheduleValidator before persistence.
    """

    async def generate_schedule(
        self,
        db: AsyncSession,
        user: User,
        start_date: date,
        end_date: Optional[date] = None,
        apply_minimum_disruption: bool = False,
        current_time_hhmm: Optional[str] = None,
        respect_current_time: bool = True,
        focus_start_hhmm: Optional[str] = None,
        focus_end_hhmm: Optional[str] = None,
        work_start_hhmm: Optional[str] = None,
        work_end_hhmm: Optional[str] = None,
        enforce_daily_focus_cap: bool = False,
    ) -> ScheduleProposalResponse:
        async with user_schedule_locks.get(user.id):
            return await self._generate_schedule_locked(
                db=db,
                user=user,
                start_date=start_date,
                end_date=end_date,
                apply_minimum_disruption=apply_minimum_disruption,
                current_time_hhmm=current_time_hhmm,
                respect_current_time=respect_current_time,
                focus_start_hhmm=focus_start_hhmm,
                focus_end_hhmm=focus_end_hhmm,
                work_start_hhmm=work_start_hhmm,
                work_end_hhmm=work_end_hhmm,
                enforce_daily_focus_cap=enforce_daily_focus_cap,
            )

    async def _generate_schedule_locked(
        self,
        db: AsyncSession,
        user: User,
        start_date: date,
        end_date: Optional[date] = None,
        apply_minimum_disruption: bool = False,
        current_time_hhmm: Optional[str] = None,
        respect_current_time: bool = True,
        focus_start_hhmm: Optional[str] = None,
        focus_end_hhmm: Optional[str] = None,
        work_start_hhmm: Optional[str] = None,
        work_end_hhmm: Optional[str] = None,
        enforce_daily_focus_cap: bool = False,
    ) -> ScheduleProposalResponse:
        if end_date is None:
            end_date = start_date + timedelta(days=6)
        max_days = max(1, int(settings.SCHEDULER_MAX_HORIZON_DAYS))
        if (end_date - start_date).days + 1 > max_days:
            end_date = start_date + timedelta(days=max_days - 1)

        await acquire_db_user_lock(db, user.id)

        # 1. Fetch User Preferences & Productivity Profile
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        sleep_start_str = prefs.default_sleep_start if prefs else "23:00"
        sleep_end_str = prefs.default_sleep_end if prefs else "07:00"
        transition_buf = prefs.min_break_between_tasks if prefs else 15
        max_daily_focus = prefs.max_daily_focus_minutes if prefs else 360

        prof_res = await db.execute(
            select(ProductivityProfile).where(ProductivityProfile.user_id == user.id)
        )
        profile = prof_res.scalar_one_or_none()
        focus_windows_min: List[tuple[int, int]] = []
        if focus_start_hhmm or focus_end_hhmm:
            fs = _clock_token_to_minutes(focus_start_hhmm or (profile.energy_peak_start if profile else "09:00"))
            fe = _clock_token_to_minutes(focus_end_hhmm or (profile.energy_peak_end if profile else "17:00"))
            if fs is None:
                fs = 9 * 60
            if fe is None or fe <= fs:
                fe = max(fs + 120, 17 * 60)
            focus_windows_min.append((fs, fe))
        elif profile and profile.focus_windows:
            for blk in profile.focus_windows:
                fs = _clock_token_to_minutes(blk.get("start", ""))
                fe = _clock_token_to_minutes(blk.get("end", ""))
                if fs is not None and fe is not None and fe > fs:
                    focus_windows_min.append((fs, fe))

        if not focus_windows_min:
            focus_start_str = profile.energy_peak_start if profile else "09:00"
            focus_end_str = profile.energy_peak_end if profile else "17:00"
            fs = _clock_token_to_minutes(focus_start_str)
            fe = _clock_token_to_minutes(focus_end_str)
            if fs is None:
                fs = 9 * 60
            if fe is None or fe <= fs:
                fe = max(fs + 120, 17 * 60)
            focus_windows_min.append((fs, fe))

        focus_start_min, focus_end_min = focus_windows_min[0]

        dip_start_min = _clock_token_to_minutes(profile.afternoon_dip_start if profile else "15:00") or 15 * 60
        dip_end_min = _clock_token_to_minutes(profile.afternoon_dip_end if profile else "16:30") or 16 * 60 + 30

        peak_window = "morning"
        if focus_start_min >= 17 * 60:
            peak_window = "evening"
        elif focus_start_min >= 12 * 60:
            peak_window = "afternoon"

        # 2. Calculate Availability over Range
        availability = await availability_engine.calculate_range_availability(
            db=db, user=user, start_date=start_date, end_date=end_date
        )

        # 3. Fetch Candidate Tasks & Eligible Sunday Backlog IDs
        sunday_recovery_enabled = prefs.sunday_recovery_enabled if prefs else True
        tasks_res = await db.execute(
            select(Task)
            .where(
                Task.user_id == user.id,
                Task.status.in_(["inbox", "scheduled", "in_progress", "partially_completed"]),
            )
            .order_by(Task.priority.asc(), Task.deadline.is_(None), Task.deadline.asc(), Task.created_at.asc())
            .limit(max(10, int(settings.SCHEDULER_MAX_TASKS)))
        )
        candidate_tasks = tasks_res.scalars().all()

        backlog_task_ids: Set[str] = set()
        if sunday_recovery_enabled:
            backlog_res = await db.execute(
                select(TaskBacklog.task_id).where(
                    TaskBacklog.user_id == user.id,
                    TaskBacklog.eligible_for_sunday.is_(True),
                    TaskBacklog.is_archived.is_(False),
                )
            )
            explicit_backlog_ids: Set[str] = {row[0] for row in backlog_res.all()}

            # Determine Sunday reference date in or next after range
            days_to_sun = (6 - start_date.weekday()) % 7
            sunday_ref = start_date + timedelta(days=days_to_sun)

            for t in candidate_tasks:
                created_d = t.created_at.date() if t.created_at else None
                if is_task_sunday_eligible(
                    task_id=t.id,
                    status=t.status,
                    postponement_count=t.postponement_count,
                    backlog_ids=explicit_backlog_ids,
                    deadline=t.deadline,
                    created_date=created_d,
                    sunday_date=sunday_ref,
                ):
                    backlog_task_ids.add(t.id)

        # 4. Existing confirmed block start times & user-locked placements
        # User-locked confirmed blocks (is_locked=True) are ALWAYS preserved regardless of
        # apply_minimum_disruption so Plan My Day never moves, resizes, or splits pinned items.
        existing_starts: Dict[str, datetime] = {}
        locked_refs: Dict[str, Tuple[datetime, int]] = {}
        confirmed_anchors_by_day: Dict[date, List[Tuple[int, int]]] = {}
        cur_sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc())
            .limit(1)
        )
        cur_sched = cur_sched_res.scalar_one_or_none()
        if cur_sched:
            blk_res = await db.execute(
                select(ScheduleBlock).where(ScheduleBlock.schedule_id == cur_sched.id)
            )
            for blk in blk_res.scalars().all():
                st = blk.start_at if blk.start_at.tzinfo else blk.start_at.replace(tzinfo=timezone.utc)
                en = blk.end_at if blk.end_at.tzinfo else blk.end_at.replace(tzinfo=timezone.utc)
                if blk.block_type in ("COMMITMENT", "BUFFER", "PROTECTED_SLEEP", "ROUTINE") and en > st:
                    d_cur = max(start_date, st.date())
                    d_end = min(end_date, en.date())
                    while d_cur <= d_end:
                        d_s = datetime.combine(d_cur, time.min, tzinfo=timezone.utc)
                        d_e = d_s + timedelta(days=1)
                        sm = max(0, int((max(st, d_s) - d_s).total_seconds() // 60))
                        em = min(1440, int((min(en, d_e) - d_s).total_seconds() // 60))
                        if em > sm:
                            confirmed_anchors_by_day.setdefault(d_cur, []).append((sm, em))
                        d_cur += timedelta(days=1)
                if not blk.reference_id:
                    continue
                if not (start_date <= st.date() <= end_date):
                    continue
                if blk.is_locked and blk.reference_id not in locked_refs:
                    locked_dur = max(15, int((en - st).total_seconds() // 60))
                    locked_refs[blk.reference_id] = (st, locked_dur)
                if apply_minimum_disruption and blk.reference_id not in existing_starts:
                    existing_starts[blk.reference_id] = st

        # 5. Build Sleep Windows & FreeSlots for OR-Tools CP-SAT
        sleep_windows = build_sleep_windows(
            start_date=start_date,
            end_date=end_date,
            sleep_start_str=sleep_start_str,
            sleep_end_str=sleep_end_str,
            tzinfo=timezone.utc,
        )

        def _fmt_12h(mins: int) -> str:
            h24 = (mins // 60) % 24
            m = mins % 60
            ap = "PM" if h24 >= 12 else "AM"
            h12 = h24 % 12 or 12
            return f"{h12:02d}:{m:02d} {ap}"

        now_ceil_min: Optional[int] = None
        if respect_current_time and current_time_hhmm:
            parsed_now = _clock_token_to_minutes(current_time_hhmm)
            if parsed_now is not None:
                now_ceil_min = min(1440, ((parsed_now + 14) // 15) * 15)

        work_bound_s = _clock_token_to_minutes(work_start_hhmm) if work_start_hhmm else None
        work_bound_e = _clock_token_to_minutes(work_end_hhmm) if work_end_hhmm else None

        horizon_start = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        free_slots: List[FreeSlot] = []
        slot_idx = 0
        today_windows_12h: List[str] = []
        remaining_today_minutes = 0
        today_usable_minutes = 0

        def _subtract_anchors(segs: List[Tuple[int, int]], anchors: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            cur_segs = list(segs)
            for bs, be in anchors:
                nxt: List[Tuple[int, int]] = []
                for s_x, e_x in cur_segs:
                    if be <= s_x or bs >= e_x:
                        nxt.append((s_x, e_x))
                    else:
                        if bs > s_x:
                            nxt.append((s_x, bs))
                        if be < e_x:
                            nxt.append((be, e_x))
                cur_segs = nxt
            return cur_segs

        for day in availability.days:
            is_sunday = day.target_date.weekday() == 6
            is_day_zero = day.target_date == start_date
            if is_day_zero:
                today_usable_minutes = day.usable_work_minutes

            day_anchors = confirmed_anchors_by_day.get(day.target_date, [])
            for interval in day.free_intervals:
                if interval.is_usable_work and interval.duration_minutes > 0:
                    s_dt = interval.start_at
                    e_dt = interval.end_at
                    s_m = s_dt.hour * 60 + s_dt.minute
                    e_m = e_dt.hour * 60 + e_dt.minute
                    if e_m <= s_m:
                        e_m = 1440

                    if is_day_zero:
                        if work_bound_s is not None:
                            s_m = max(s_m, work_bound_s)
                        if work_bound_e is not None:
                            e_m = min(e_m, work_bound_e)
                        if e_m - s_m >= 15:
                            today_windows_12h.append(f"{_fmt_12h(s_m)} – {_fmt_12h(e_m)}")
                        if now_ceil_min is not None:
                            locked_today_starts = [
                                st.hour * 60 + st.minute
                                for st, _ in locked_refs.values()
                                if st.date() == start_date and (st.hour * 60 + st.minute) >= s_m
                            ]
                            eff_now = min([now_ceil_min, *locked_today_starts]) if locked_today_starts else now_ceil_min
                            s_m = max(s_m, eff_now)
                        if e_m - s_m >= 15:
                            remaining_today_minutes += e_m - s_m

                    for seg_s, seg_e in _subtract_anchors([(s_m, e_m)], day_anchors):
                        if seg_e - seg_s >= 15:
                            adj_start = datetime.combine(day.target_date, time.min, tzinfo=timezone.utc) + timedelta(minutes=seg_s)
                            adj_end = datetime.combine(day.target_date, time.min, tzinfo=timezone.utc) + timedelta(minutes=seg_e)
                            free_slots.append(
                                FreeSlot(
                                    slot_index=slot_idx,
                                    target_date=day.target_date,
                                    start_at=adj_start,
                                    end_at=adj_end,
                                    duration_minutes=seg_e - seg_s,
                                    is_sunday=is_sunday,
                                    time_of_day=classify_time_of_day(adj_start),
                                )
                            )
                            slot_idx += 1

        learned_windows = await productivity_predictor.learn_preferred_windows(db, user)
        calibrated_tasks_applied = 0

        task_specs: List[SchedulingTaskSpec] = []
        task_deadlines: Dict[str, Optional[datetime]] = {}
        task_dependencies: Dict[str, List[str]] = {}
        preloaded_sessions = (
            await productivity_predictor._load_completed_sessions(db, user)
            if candidate_tasks
            else []
        )
        for t in candidate_tasks:
            locked_info = locked_refs.get(t.id)
            intent_mode, intent_s, intent_e = extract_task_time_intent(t.description, t.title)
            if intent_mode == "none":
                req_fallback = extract_requested_time_window(t.description)
                if req_fallback is not None:
                    intent_mode = "fixed"
                    intent_s, intent_e = req_fallback

            eff_window = t.preferred_window
            if eff_window == "any" and t.category in learned_windows:
                learned_pref = learned_windows[t.category]
                if learned_pref.completed_sessions >= 2:
                    eff_window = learned_pref.recommended_window

            dl = t.deadline
            if dl and dl.tzinfo is None:
                dl = dl.replace(tzinfo=timezone.utc)
            task_deadlines[t.id] = dl
            task_dependencies[t.id] = t.dependencies

            dur = t.remaining_effort or t.estimated_duration
            req_s: Optional[int] = None
            req_e: Optional[int] = None
            win_s: Optional[int] = None
            win_e: Optional[int] = None
            splittable_flag = t.splittable
            existing_start_val: Optional[datetime] = existing_starts.get(t.id)
            is_locked_flag = False

            if locked_info is not None:
                # Preserve exact locked start time & duration regardless of recalibration
                existing_start_val, dur = locked_info
                is_locked_flag = True
                splittable_flag = False
                eff_time_mode = "fixed" if intent_mode == "fixed" else "fixed"
            elif intent_mode == "fixed" and intent_s is not None and intent_e is not None:
                eff_time_mode = "fixed"
                dur = max(15, intent_e - intent_s)
                req_s, req_e = intent_s, intent_e
                splittable_flag = False
                existing_start_val = None
            else:
                # Apply learned duration calibration once empirical evidence exists (sample_count >= 2)
                pred = await productivity_predictor.predict_duration(
                    db=db,
                    user=user,
                    estimated_duration=dur,
                    category=t.category,
                    cognitive_load=t.cognitive_load,
                    task_id=t.id,
                    preloaded_rows=preloaded_sessions,
                )
                if pred.sample_count >= 2 and pred.predicted_minutes != dur:
                    dur = pred.predicted_minutes
                    calibrated_tasks_applied += 1

                if intent_mode == "window" and intent_s is not None and intent_e is not None:
                    eff_time_mode = "window"
                    win_s, win_e = intent_s, intent_e
                elif dl is not None:
                    eff_time_mode = "deadline"
                elif eff_window != "any":
                    eff_time_mode = "preference_only"
                else:
                    eff_time_mode = "duration_only"

            created_ts = float(t.created_at.timestamp()) if getattr(t, "created_at", None) else 0.0

            task_specs.append(
                SchedulingTaskSpec(
                    task_id=t.id,
                    title=t.title,
                    duration_minutes=dur,
                    priority=t.priority,
                    cognitive_load=t.cognitive_load,
                    preferred_window=eff_window,
                    splittable=splittable_flag,
                    min_session_duration=t.min_session_duration,
                    deadline=dl,
                    dependencies=t.dependencies,
                    is_sunday_eligible=t.id in backlog_task_ids,
                    existing_start_at=existing_start_val,
                    requested_start_min=req_s,
                    requested_end_min=req_e,
                    time_mode=eff_time_mode,
                    is_locked=is_locked_flag,
                    window_start_min=win_s,
                    window_end_min=win_e,
                    created_order_ts=created_ts,
                )
            )

        # 6. Run Google OR-Tools CP-SAT Solver
        cfg = HardConstraintConfig(
            transition_buffer_minutes=transition_buf,
            solver_time_limit_seconds=3.0,
            sunday_only_backlog=True,
        )
        scheduled_blocks, unscheduled_tasks, diagnostics = await asyncio.to_thread(
            ortools_optimizer.solve,
            tasks=task_specs,
            free_slots=free_slots,
            horizon_start=horizon_start,
            config=cfg,
            apply_minimum_disruption=apply_minimum_disruption,
            peak_window=peak_window,
            focus_start_min=focus_start_min,
            focus_end_min=focus_end_min,
            focus_windows=focus_windows_min,
            dip_start_min=dip_start_min,
            dip_end_min=dip_end_min,
            max_daily_focus_minutes=max_daily_focus,
            enforce_daily_focus_cap=enforce_daily_focus_cap,
        )
        diagnostics["focus_window_12h"] = ", ".join(
            f"{_fmt_12h(fs)} – {_fmt_12h(fe)}" for fs, fe in focus_windows_min
        )
        diagnostics["today_working_hours_12h"] = ", ".join(today_windows_12h) if today_windows_12h else "No open windows"
        diagnostics["today_usable_minutes"] = today_usable_minutes
        diagnostics["remaining_today_minutes"] = remaining_today_minutes if now_ceil_min is not None else today_usable_minutes
        diagnostics["max_daily_focus_minutes"] = max_daily_focus
        diagnostics["respect_current_time"] = bool(respect_current_time and current_time_hhmm)

        # 7. Independent Deterministic Validation before Persistence (auto-repair any edge violations instead of 500)
        is_valid, violations = schedule_validator.validate_schedule(
            blocks=scheduled_blocks,
            sleep_windows=sleep_windows,
            task_dependencies=task_dependencies,
            task_deadlines=task_deadlines,
            backlog_task_ids=backlog_task_ids,
            user_timezone=user.timezone,
        )

        spec_by_id = {sp.task_id: sp for sp in task_specs}
        repair_rounds = 0
        while not is_valid and scheduled_blocks and repair_rounds < 8:
            repair_rounds += 1
            dropped_id: Optional[str] = None
            violation_msg = violations[0] if violations else "Constraint violation"

            # Find lowest-priority block offending any violation string (match title cleanly)
            prio_rank_map = {"P4": 0, "P3": 1, "P2": 2, "P1": 3}
            matching = [
                b for b in scheduled_blocks
                if b.title and b.title in violation_msg
            ]
            unlocked_matching = [b for b in matching if not b.is_locked]
            unlocked_all = [b for b in scheduled_blocks if not b.is_locked]
            target_blk = (
                min(unlocked_matching, key=lambda b: prio_rank_map.get((b.metadata or {}).get("priority", "P3"), 1))
                if unlocked_matching
                else (
                    min(matching, key=lambda b: prio_rank_map.get((b.metadata or {}).get("priority", "P3"), 1))
                    if matching
                    else min(
                        unlocked_all or scheduled_blocks,
                        key=lambda b: prio_rank_map.get((b.metadata or {}).get("priority", "P3"), 1),
                    )
                )
            )
            dropped_id = target_blk.reference_id
            scheduled_blocks = [
                b for b in scheduled_blocks
                if (b.reference_id != dropped_id if dropped_id else b.id != target_blk.id)
            ]
            if dropped_id and not any(u.task_id == dropped_id for u in unscheduled_tasks):
                from app.schemas.schedule import UnscheduledTaskDetail

                sp = spec_by_id.get(dropped_id)
                unscheduled_tasks.append(
                    UnscheduledTaskDetail(
                        task_id=dropped_id,
                        title=sp.title if sp else target_blk.title,
                        estimated_duration=sp.duration_minutes if sp else target_blk.duration_minutes,
                        priority=sp.priority if sp else "P3",
                        reason=f"Automatically deferred during conflict repair: {violation_msg}",
                        suggested_action="Adjust deadline, dependencies, or working hours and re-run Plan My Day.",
                    )
                )
            is_valid, violations = schedule_validator.validate_schedule(
                blocks=scheduled_blocks,
                sleep_windows=sleep_windows,
                task_dependencies=task_dependencies,
                task_deadlines=task_deadlines,
                backlog_task_ids=backlog_task_ids,
                user_timezone=user.timezone,
            )

        if not is_valid:
            scheduled_blocks = []
            diagnostics["validation_recovered_empty"] = True
        elif repair_rounds > 0:
            diagnostics["validation_repair_rounds"] = repair_rounds

        # 8. Evidence-based Confidence Score
        total_tasks = len(candidate_tasks) or 1
        unscheduled_ratio = len(unscheduled_tasks) / total_tasks
        raw_confidence = 1.0 - (0.4 * unscheduled_ratio)
        confidence_score = round(max(0.2, min(1.0, raw_confidence)), 2)

        scheduled_blocks.sort(key=lambda b: (b.start_at, b.end_at, b.reference_id or "", b.id))

        diagnostics["total_usable_capacity_minutes"] = availability.total_usable_work_minutes
        diagnostics["personalization_calibrated_tasks"] = calibrated_tasks_applied

        # 9. Persist Proposed Schedule Record and Blocks
        sched_id = str(uuid.uuid4())
        schedule_record = Schedule(
            id=sched_id,
            user_id=user.id,
            version_number=1,
            start_date=start_date,
            end_date=end_date,
            status="proposed",
            solver_score=float(diagnostics.get("objective_value", 0.0)),
            confidence_score=confidence_score,
            explanation_json=json.dumps(
                {
                    "scheduled": len(scheduled_blocks),
                    "unscheduled": len(unscheduled_tasks),
                    "capacity_minutes": availability.total_usable_work_minutes,
                    "solver": diagnostics.get("solver_engine", "OR-Tools-CP-SAT"),
                    "unscheduled_tasks": [u.model_dump(mode="json") for u in unscheduled_tasks],
                    "objective_diagnostics": diagnostics,
                }
            ),
        )
        db.add(schedule_record)
        await db.flush()

        for b in scheduled_blocks:
            block_record = ScheduleBlock(
                id=b.id,
                schedule_id=schedule_record.id,
                block_type=b.block_type,
                reference_id=b.reference_id,
                start_at=b.start_at,
                end_at=b.end_at,
                title=b.title,
                is_locked=b.is_locked,
            )
            db.add(block_record)

        await db.commit()

        return ScheduleProposalResponse(
            schedule_id=sched_id,
            version_number=schedule_record.version_number,
            status=schedule_record.status,
            start_date=start_date,
            end_date=end_date,
            confidence_score=confidence_score,
            scheduled_task_count=len(scheduled_blocks),
            unscheduled_task_count=len(unscheduled_tasks),
            blocks=scheduled_blocks,
            unscheduled_tasks=unscheduled_tasks,
            objective_diagnostics=diagnostics,
            validation_status="VALIDATED_ZERO_VIOLATIONS",
        )


scheduling_optimizer = SchedulingOptimizer()
