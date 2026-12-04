from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
import uuid

from ortools.sat.python import cp_model

from app.schemas.schedule import ScheduleBlockSchema, UnscheduledTaskDetail
from app.scheduling.constraints import (
    FreeSlot,
    HardConstraintConfig,
    SchedulingTaskSpec,
)


class ORToolsCPSATScheduler:
    """
    Deterministic Google OR-Tools CP-SAT schedule optimizer.
    LLM/AI produces validated SchedulingTaskSpec attributes; OR-Tools computes the
    actual timetable enforcing hard constraints (H1-H7) and soft objectives.
    """

    PRIORITY_WEIGHTS = {
        "P1": 10_000_000,
        "P2": 2_500_000,
        "P3": 600_000,
        "P4": 120_000,
    }
    # Hierarchical multipliers ensure higher-priority tasks are NEVER outbid for Today/Focus slots
    # by multiple lower-priority tasks stacked together.
    PRIORITY_HIERARCHY_MULT = {
        "P1": 1000,
        "P2": 240,
        "P3": 60,
        "P4": 10,
    }

    def solve(
        self,
        tasks: List[SchedulingTaskSpec],
        free_slots: List[FreeSlot],
        horizon_start: datetime,
        config: Optional[HardConstraintConfig] = None,
        apply_minimum_disruption: bool = False,
        peak_window: str = "morning",
        focus_start_min: int = 540,
        focus_end_min: int = 1020,
        focus_windows: Optional[List[Tuple[int, int]]] = None,
        dip_start_min: int = 900,
        dip_end_min: int = 990,
        max_daily_focus_minutes: int = 600,
        enforce_daily_focus_cap: bool = False,
    ) -> Tuple[List[ScheduleBlockSchema], List[UnscheduledTaskDetail], Dict[str, object]]:
        cfg = config or HardConstraintConfig()
        blocks, unscheduled, diag = self._solve_once(
            tasks=tasks,
            free_slots=free_slots,
            horizon_start=horizon_start,
            config=cfg,
            apply_minimum_disruption=apply_minimum_disruption,
            peak_window=peak_window,
            focus_start_min=focus_start_min,
            focus_end_min=focus_end_min,
            focus_windows=focus_windows,
            dip_start_min=dip_start_min,
            dip_end_min=dip_end_min,
            max_daily_focus_minutes=max_daily_focus_minutes,
            enforce_daily_focus_cap=enforce_daily_focus_cap,
        )
        if not tasks or not free_slots:
            return blocks, unscheduled, diag

        # Adaptive split pass for splittable tasks that either could not fit contiguously
        # OR missed Today even though Today has enough fragmented open intervals to hold them.
        today_date = horizon_start.date()
        max_slot_overall = max((s.duration_minutes for s in free_slots), default=0)
        max_slot_today = max(
            (s.duration_minutes for s in free_slots if s.target_date == today_date),
            default=0,
        )
        total_open_today = sum(
            s.duration_minutes for s in free_slots if s.target_date == today_date
        )

        unscheduled_ids = {u.task_id for u in unscheduled}
        block_dates_by_ref: Dict[str, set] = {}
        for blk in blocks:
            if blk.reference_id:
                block_dates_by_ref.setdefault(blk.reference_id, set()).add(blk.start_at.date())

        split_candidates: set[str] = set()
        for t in tasks:
            if (
                not t.splittable
                or t.is_locked
                or t.time_mode in ("fixed", "fixed_start")
                or t.requested_start_min is not None
            ):
                continue
            min_sess = max(30, min(90, int(t.min_session_duration or 30)))
            if t.duration_minutes < min_sess * 2:
                continue
            if t.task_id in unscheduled_ids and t.duration_minutes > max_slot_overall:
                split_candidates.add(t.task_id)
            elif (
                today_date not in block_dates_by_ref.get(t.task_id, set())
                and t.duration_minutes > max_slot_today
                and total_open_today >= t.duration_minutes
            ):
                split_candidates.add(t.task_id)

        if not split_candidates:
            diag["split_tasks_count"] = 0
            return blocks, unscheduled, diag

        expanded_tasks: List[SchedulingTaskSpec] = []
        split_id_to_last_part: Dict[str, str] = {}
        part_to_orig: Dict[str, str] = {}
        max_chunk_cap = max(60, min(max_slot_today or max_slot_overall or 120, 120))

        # Precompute mapping so dependent tasks depend on the final chunk of any split prerequisite
        for t in tasks:
            if t.task_id in split_candidates:
                min_sess = max(30, min(60, int(t.min_session_duration or 30)))
                chunk_target = max(min_sess, min(max_chunk_cap, (t.duration_minutes + 1) // 2))
                num_parts = max(2, min(8, (t.duration_minutes + chunk_target - 1) // chunk_target))
                split_id_to_last_part[t.task_id] = f"{t.task_id}__part_{num_parts}"

        for t in tasks:
            remapped_deps = [split_id_to_last_part.get(d, d) for d in t.dependencies]
            if t.task_id not in split_candidates:
                if remapped_deps != t.dependencies:
                    expanded_tasks.append(
                        SchedulingTaskSpec(
                            task_id=t.task_id,
                            title=t.title,
                            duration_minutes=t.duration_minutes,
                            priority=t.priority,
                            cognitive_load=t.cognitive_load,
                            preferred_window=t.preferred_window,
                            splittable=t.splittable,
                            min_session_duration=t.min_session_duration,
                            deadline=t.deadline,
                            dependencies=remapped_deps,
                            is_sunday_eligible=t.is_sunday_eligible,
                            existing_start_at=t.existing_start_at,
                            requested_start_min=t.requested_start_min,
                            requested_end_min=t.requested_end_min,
                            time_mode=t.time_mode,
                            is_locked=t.is_locked,
                            window_start_min=t.window_start_min,
                            window_end_min=t.window_end_min,
                            created_order_ts=t.created_order_ts,
                        )
                    )
                else:
                    expanded_tasks.append(t)
                continue

            min_sess = max(30, min(60, int(t.min_session_duration or 30)))
            chunk_target = max(min_sess, min(max_chunk_cap, (t.duration_minutes + 1) // 2))
            num_parts = max(2, min(8, (t.duration_minutes + chunk_target - 1) // chunk_target))
            base_dur = (t.duration_minutes // num_parts // 15) * 15
            if base_dur < 30:
                base_dur = t.duration_minutes // num_parts
            remaining_dur = t.duration_minutes
            prev_part_id: Optional[str] = None
            for idx_p in range(1, num_parts + 1):
                part_dur = remaining_dur if idx_p == num_parts else min(remaining_dur - (num_parts - idx_p) * 30, base_dur)
                remaining_dur -= part_dur
                part_id = f"{t.task_id}__part_{idx_p}"
                part_to_orig[part_id] = t.task_id
                part_deps = remapped_deps if idx_p == 1 else ([prev_part_id] if prev_part_id else [])
                expanded_tasks.append(
                    SchedulingTaskSpec(
                        task_id=part_id,
                        title=f"{t.title} (Part {idx_p}/{num_parts})",
                        duration_minutes=max(15, part_dur),
                        priority=t.priority,
                        cognitive_load=t.cognitive_load,
                        preferred_window=t.preferred_window,
                        splittable=False,
                        min_session_duration=t.min_session_duration,
                        deadline=t.deadline,
                        dependencies=part_deps,
                        is_sunday_eligible=t.is_sunday_eligible,
                        existing_start_at=t.existing_start_at if idx_p == 1 else None,
                        time_mode=t.time_mode,
                        window_start_min=t.window_start_min,
                        window_end_min=t.window_end_min,
                        created_order_ts=t.created_order_ts,
                    )
                )
                prev_part_id = part_id

        split_blocks, split_unsched, split_diag = self._solve_once(
            tasks=expanded_tasks,
            free_slots=free_slots,
            horizon_start=horizon_start,
            config=cfg,
            apply_minimum_disruption=apply_minimum_disruption,
            peak_window=peak_window,
            focus_start_min=focus_start_min,
            focus_end_min=focus_end_min,
            focus_windows=focus_windows,
            dip_start_min=dip_start_min,
            dip_end_min=dip_end_min,
            max_daily_focus_minutes=max_daily_focus_minutes,
            enforce_daily_focus_cap=enforce_daily_focus_cap,
        )

        # Normalize split blocks back to original task reference_id (only keep fully scheduled split tasks!)
        placed_parts_by_orig: Dict[str, List[ScheduleBlockSchema]] = {}
        final_split_blocks: List[ScheduleBlockSchema] = []
        partial_drop_orig_ids: set[str] = set()
        expected_parts_count: Dict[str, int] = {}
        for orig_id in part_to_orig.values():
            expected_parts_count[orig_id] = expected_parts_count.get(orig_id, 0) + 1

        for blk in split_blocks:
            orig_id = part_to_orig.get(blk.reference_id or "")
            if orig_id:
                placed_parts_by_orig.setdefault(orig_id, []).append(blk)
            else:
                final_split_blocks.append(blk)

        task_lookup = {t.task_id: t for t in tasks}
        split_unsched_orig: Dict[str, UnscheduledTaskDetail] = {}
        for u in split_unsched:
            orig_id = part_to_orig.get(u.task_id)
            if orig_id:
                partial_drop_orig_ids.add(orig_id)
            else:
                split_unsched_orig[u.task_id] = u

        split_applied = 0
        for orig_id, parts in placed_parts_by_orig.items():
            if len(parts) == expected_parts_count.get(orig_id, 0) and orig_id not in partial_drop_orig_ids:
                split_applied += 1
                for p_blk in parts:
                    final_split_blocks.append(
                        ScheduleBlockSchema(
                            id=p_blk.id,
                            block_type=p_blk.block_type,
                            reference_id=orig_id,
                            title=p_blk.title,
                            start_at=p_blk.start_at,
                            end_at=p_blk.end_at,
                            duration_minutes=p_blk.duration_minutes,
                            is_locked=p_blk.is_locked,
                            metadata={**(p_blk.metadata or {}), "split_session": True},
                        )
                    )
            else:
                partial_drop_orig_ids.add(orig_id)

        for orig_id in partial_drop_orig_ids:
            orig_t = task_lookup.get(orig_id)
            if orig_t:
                split_unsched_orig[orig_id] = self._build_unscheduled_detail(
                    orig_t,
                    reason="Could not fit all split sessions within available open intervals and daily focus cap.",
                    suggestion="Expand working hours or raise daily focus limit in preferences.",
                )

        # Keep split solution only if it schedules at least as many original tasks AND
        # reduces unscheduled high-priority tasks or places more today work cleanly
        orig_sched_refs = {b.reference_id for b in blocks if b.reference_id}
        split_sched_refs = {b.reference_id for b in final_split_blocks if b.reference_id}
        orig_weight_sum = sum(
            self.PRIORITY_WEIGHTS.get(task_lookup[tid].priority, 10_000)
            for tid in orig_sched_refs
            if tid in task_lookup
        )
        split_weight_sum = sum(
            self.PRIORITY_WEIGHTS.get(task_lookup[tid].priority, 10_000)
            for tid in split_sched_refs
            if tid in task_lookup
        )
        orig_today_refs = {b.reference_id for b in blocks if b.reference_id and b.start_at.date() == today_date}
        split_today_refs = {b.reference_id for b in final_split_blocks if b.reference_id and b.start_at.date() == today_date}

        if split_weight_sum > orig_weight_sum or (
            split_weight_sum == orig_weight_sum
            and (
                len(split_sched_refs) > len(orig_sched_refs)
                or (len(split_sched_refs) == len(orig_sched_refs) and len(split_today_refs) > len(orig_today_refs))
            )
        ):
            final_split_blocks.sort(key=lambda b: b.start_at)
            final_unsched = list(split_unsched_orig.values())
            split_diag["split_tasks_count"] = split_applied
            split_diag["feasibility"] = "FEASIBLE" if not final_unsched else "PARTIAL_OVERFLOW"
            return final_split_blocks, final_unsched, split_diag

        diag["split_tasks_count"] = 0
        return blocks, unscheduled, diag

    def _solve_once(
        self,
        tasks: List[SchedulingTaskSpec],
        free_slots: List[FreeSlot],
        horizon_start: datetime,
        config: Optional[HardConstraintConfig] = None,
        apply_minimum_disruption: bool = False,
        peak_window: str = "morning",
        focus_start_min: int = 540,
        focus_end_min: int = 1020,
        focus_windows: Optional[List[Tuple[int, int]]] = None,
        dip_start_min: int = 900,
        dip_end_min: int = 990,
        max_daily_focus_minutes: int = 600,
        enforce_daily_focus_cap: bool = False,
    ) -> Tuple[List[ScheduleBlockSchema], List[UnscheduledTaskDetail], Dict[str, object]]:
        cfg = config or HardConstraintConfig()
        if not tasks:
            return [], [], {
                "solver_engine": "OR-Tools-CP-SAT",
                "solver_status": "OPTIMAL",
                "hard_constraint_violations": 0,
                "feasibility": "FEASIBLE",
            }

        if not free_slots:
            unscheduled = [
                self._build_unscheduled_detail(
                    t,
                    reason="No usable uncommitted work intervals available in the planning window.",
                    suggestion="Free up flexible routines or expand the target planning range.",
                )
                for t in tasks
            ]
            return [], unscheduled, {
                "solver_engine": "OR-Tools-CP-SAT",
                "solver_status": "INFEASIBLE_CAPACITY",
                "hard_constraint_violations": 0,
                "feasibility": "AT_RISK",
            }

        # Canonical deterministic ordering for repeatable outputs (Spec Rule #8)
        prio_rank = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}

        def to_min(dt: datetime) -> int:
            return int((dt - horizon_start).total_seconds() // 60)

        def to_dt(mins: int) -> datetime:
            return horizon_start + timedelta(minutes=mins)

        ordered_slots = sorted(free_slots, key=lambda s: (s.start_at, s.slot_index))
        earliest_feasible_min = min((max(0, to_min(s.start_at)) for s in ordered_slots), default=0)

        def _canonical_task_key(t: SchedulingTaskSpec) -> Tuple[int, float, int, float, float, str]:
            is_pinned = (
                0
                if (
                    t.is_locked
                    or (t.time_mode in ("fixed", "fixed_start") and t.requested_start_min is not None)
                )
                else 1
            )
            if t.deadline:
                dl_min = to_min(t.deadline)
                slack = float(dl_min - earliest_feasible_min - max(10, int(t.duration_minutes)))
            else:
                slack = 10_000_000.0
            dl_ts = t.deadline.timestamp() if t.deadline else 10_000_000_000.0
            return (
                is_pinned,
                slack,
                prio_rank.get(t.priority, 2),
                dl_ts,
                t.created_order_ts,
                t.task_id,
            )

        ordered_tasks = sorted(tasks, key=_canonical_task_key)

        model = cp_model.CpModel()
        buf = cfg.transition_buffer_minutes

        # Normalize slots into integer minute ranges relative to horizon_start
        slot_bounds: Dict[int, Tuple[int, int, FreeSlot]] = {}
        max_horizon_end = 0
        for s in ordered_slots:
            s_min = max(0, to_min(s.start_at))
            e_min = max(s_min, to_min(s.end_at))
            if e_min > s_min:
                slot_bounds[s.slot_index] = (s_min, e_min, s)
                max_horizon_end = max(max_horizon_end, e_min)

        task_by_id = {t.task_id: t for t in ordered_tasks}
        is_scheduled: Dict[str, cp_model.IntVar] = {}
        task_start_var: Dict[str, cp_model.IntVar] = {}
        task_end_var: Dict[str, cp_model.IntVar] = {}
        # (task_id, slot_idx) -> (assign_bool, start_var, end_var, interval_var)
        assignments: Dict[Tuple[str, int], Tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar]] = {}
        slot_intervals: Dict[int, List[cp_model.IntervalVar]] = {idx: [] for idx in slot_bounds}
        daily_load_terms: Dict[object, List[Tuple[int, cp_model.IntVar, bool]]] = {}
        task_slack_map: Dict[str, Optional[int]] = {}
        pinned_task_ids: set[str] = set()

        objective_terms: List[cp_model.LinearExpr] = []

        for t_idx, task in enumerate(ordered_tasks):
            dur = max(10, int(task.duration_minutes))
            sched_var = model.NewBoolVar(f"sched_{t_idx}")
            is_scheduled[task.task_id] = sched_var

            t_start = model.NewIntVar(0, max_horizon_end, f"t_start_{t_idx}")
            t_end = model.NewIntVar(0, max_horizon_end, f"t_end_{t_idx}")
            task_start_var[task.task_id] = t_start
            task_end_var[task.task_id] = t_end

            deadline_min = to_min(task.deadline) if task.deadline else None
            slack_mins: Optional[int] = (
                (deadline_min - earliest_feasible_min - dur) if deadline_min is not None else None
            )
            task_slack_map[task.task_id] = slack_mins

            # Detect pinned/protected commitments (Spec Rules #1 and #7):
            # - Fixed time range ('fixed' / 'fixed_start') on day 0
            # - Explicitly user-locked existing confirmed block
            pinned_start_min: Optional[int] = None
            if task.is_locked and task.existing_start_at is not None:
                ex_min = to_min(task.existing_start_at)
                if ex_min >= 0:
                    pinned_start_min = ex_min
            elif (
                task.time_mode in ("fixed", "fixed_start")
                and task.requested_start_min is not None
                and task.requested_end_min is not None
            ):
                pinned_start_min = task.requested_start_min

            is_pinned_task = pinned_start_min is not None
            if is_pinned_task:
                pinned_task_ids.add(task.task_id)

            candidate_bools: List[cp_model.IntVar] = []

            for slot_idx, (s_min, e_min, slot) in slot_bounds.items():
                # Hard Constraint H5: Sunday-Only Recovery Rule
                if cfg.sunday_only_backlog and slot.is_sunday and not task.is_sunday_eligible:
                    continue

                slot_earliest = s_min
                latest_start = e_min - dur
                if deadline_min is not None:
                    latest_start = min(latest_start, deadline_min - dur)

                day_offset = (slot.target_date - horizon_start.date()).days * 1440

                # Allowed scheduling window (time_mode == "window")
                if (
                    task.time_mode == "window"
                    and task.window_start_min is not None
                    and task.window_end_min is not None
                ):
                    slot_earliest = max(slot_earliest, day_offset + task.window_start_min)
                    latest_start = min(latest_start, day_offset + task.window_end_min - dur)

                # Protected / pinned interval check: MUST fit at exact pinned start and cannot drift
                if pinned_start_min is not None:
                    if pinned_start_min < slot_earliest or pinned_start_min > latest_start:
                        continue
                    slot_earliest = pinned_start_min
                    latest_start = pinned_start_min

                if latest_start < slot_earliest:
                    continue

                assign_var = model.NewBoolVar(f"assign_{t_idx}_{slot_idx}")
                start_v = model.NewIntVar(slot_earliest, latest_start, f"start_{t_idx}_{slot_idx}")
                end_v = model.NewIntVar(slot_earliest + dur, latest_start + dur, f"end_{t_idx}_{slot_idx}")
                model.Add(end_v == start_v + dur)

                # Enforce transition buffer between consecutive tasks inside the same slot
                # while allowing the final task in a slot to reach e_min
                occ_dur = dur + buf
                occ_end_v = model.NewIntVar(slot_earliest + occ_dur, e_min + buf, f"occ_end_{t_idx}_{slot_idx}")
                model.Add(occ_end_v == start_v + occ_dur)
                interval_v = model.NewOptionalIntervalVar(
                    start_v, occ_dur, occ_end_v, assign_var, f"iv_{t_idx}_{slot_idx}"
                )

                assignments[(task.task_id, slot_idx)] = (assign_var, start_v, end_v, interval_v)
                slot_intervals[slot_idx].append(interval_v)
                candidate_bools.append(assign_var)
                daily_load_terms.setdefault(slot.target_date, []).append(
                    (dur, assign_var, is_pinned_task or task.requested_start_min is not None)
                )

                # Link task-level start/end to active slot assignment
                model.Add(t_start == start_v).OnlyEnforceIf(assign_var)
                model.Add(t_end == end_v).OnlyEnforceIf(assign_var)

                # Soft Objectives per (task, slot), scaled hierarchically by task priority
                prio_mult = self.PRIORITY_HIERARCHY_MULT.get(task.priority, 6)
                soft_bonus = 0
                f_start = day_offset + focus_start_min
                f_end = day_offset + focus_end_min
                d_start = day_offset + dip_start_min
                d_end = day_offset + dip_end_min

                # Exact pinned / requested slot priority
                if pinned_start_min is not None:
                    objective_terms.append(2_500_000 * assign_var)
                elif task.requested_start_min is not None and slot.target_date == horizon_start.date():
                    req_s = task.requested_start_min
                    if slot_earliest <= req_s <= latest_start:
                        exact_req_v = model.NewBoolVar(f"exact_req_{t_idx}_{slot_idx}")
                        model.Add(exact_req_v <= assign_var)
                        model.Add(start_v == req_s).OnlyEnforceIf(exact_req_v)
                        objective_terms.append(800_000 * exact_req_v)
                    dist_req = model.NewIntVar(0, max_horizon_end, f"dist_req_{t_idx}_{slot_idx}")
                    model.Add(dist_req >= start_v - req_s).OnlyEnforceIf(assign_var)
                    model.Add(dist_req >= req_s - start_v).OnlyEnforceIf(assign_var)
                    objective_terms.append(-10 * dist_req)

                # Anti-fragmentation: gently prefer starting flush at free-slot start outside focus windows
                if slot_earliest == s_min:
                    flush_v = model.NewBoolVar(f"flush_{t_idx}_{slot_idx}")
                    model.Add(flush_v <= assign_var)
                    model.Add(start_v == s_min).OnlyEnforceIf(flush_v)
                    objective_terms.append((400 * prio_mult) * flush_v)

                # Strongly prioritize fitting inside ANY configured Focus Window first,
                # and pack flush from the effective focus start (even if a morning routine ends inside focus).
                raw_focus_list = focus_windows or [(focus_start_min, focus_end_min)]
                matched_focus_vars: List[cp_model.IntVar] = []
                slot_overlaps_focus = False
                for fw_idx, (base_fs, base_fe) in enumerate(raw_focus_list):
                    f_start = day_offset + base_fs
                    f_end = day_offset + base_fe
                    eff_f_start = max(slot_earliest, f_start)
                    eff_f_end = min(e_min, f_end)
                    if eff_f_start < eff_f_end:
                        if eff_f_start + dur <= eff_f_end and eff_f_start <= latest_start:
                            slot_overlaps_focus = True
                            fw_v = model.NewBoolVar(f"infocus_{t_idx}_{slot_idx}_{fw_idx}")
                            model.Add(fw_v <= assign_var)
                            model.Add(start_v >= eff_f_start).OnlyEnforceIf(fw_v)
                            model.Add(end_v <= eff_f_end).OnlyEnforceIf(fw_v)
                            matched_focus_vars.append(fw_v)

                            f_flush_v = model.NewBoolVar(f"focus_flush_{t_idx}_{slot_idx}_{fw_idx}")
                            model.Add(f_flush_v <= fw_v)
                            model.Add(start_v == eff_f_start).OnlyEnforceIf(f_flush_v)
                            objective_terms.append((450 * prio_mult) * f_flush_v)
                        else:
                            soft_bonus += 20 * prio_mult
                if matched_focus_vars:
                    in_focus_v = model.NewBoolVar(f"infocus_any_{t_idx}_{slot_idx}")
                    model.Add(sum(matched_focus_vars) >= in_focus_v)
                    model.Add(sum(matched_focus_vars) <= len(matched_focus_vars) * in_focus_v)
                    if task.cognitive_load == "deep_work":
                        focus_mult = 2200
                    elif task.cognitive_load == "medium":
                        focus_mult = 1600
                    else:
                        focus_mult = 1200
                    objective_terms.append((focus_mult * prio_mult) * in_focus_v)

                # Prefer earlier contiguous minutes within the selected window/slot so consecutive tasks pack tightly
                rel_start_v = model.NewIntVar(0, max(0, e_min - slot_earliest), f"rel_start_{t_idx}_{slot_idx}")
                model.Add(rel_start_v == start_v - slot_earliest).OnlyEnforceIf(assign_var)
                model.Add(rel_start_v == 0).OnlyEnforceIf(assign_var.Not())
                objective_terms.append(-1 * rel_start_v)

                # Deadline slack urgency bonus (tight-slack tasks claim earlier slots)
                if slack_mins is not None:
                    if slack_mins <= 120:
                        soft_bonus += 1800 * prio_mult
                    elif slack_mins <= 360:
                        soft_bonus += 900 * prio_mult
                    elif slack_mins <= 720:
                        soft_bonus += 350 * prio_mult

                # Respect afternoon energy dip only when NOT inside an explicitly configured Focus Window
                if not slot_overlaps_focus and slot_earliest < d_end and e_min > d_start:
                    if task.cognitive_load == "deep_work":
                        soft_bonus = max(0, soft_bonus - 220)
                    elif task.cognitive_load in {"light", "restorative"}:
                        soft_bonus += 110

                # Preferred window match
                if task.preferred_window != "any" and task.preferred_window == slot.time_of_day:
                    soft_bonus += 35 * prio_mult
                # Match deep work to user's peak energy period
                if task.cognitive_load == "deep_work" and slot.time_of_day == peak_window:
                    soft_bonus += 35 * prio_mult
                elif task.cognitive_load in {"light", "restorative"} and slot.time_of_day != peak_window:
                    soft_bonus += 85
                # Prefer Today strictly first, then chronological Next Day (Day 1 before Day 2, etc.)
                day_offset_days = max(0, (slot.target_date - horizon_start.date()).days)
                if day_offset_days == 0:
                    soft_bonus += 4000 * prio_mult
                elif day_offset_days == 1:
                    soft_bonus += 2200 * prio_mult
                else:
                    soft_bonus += max(100, (7 - day_offset_days) * 280) * prio_mult

                # Prefer Mon-Sat over Sunday when non-backlog
                if not slot.is_sunday:
                    soft_bonus += 40
                # Earlier slot preference weighted by priority (P1 claims best earlier slots first)
                soft_bonus += max(0, 60 - slot_idx * 4) * max(1, prio_mult // 4)

                # Minimum disruption objective if task had an existing block start time
                if apply_minimum_disruption and task.existing_start_at is not None and not is_pinned_task:
                    old_min = to_min(task.existing_start_at)
                    if slot_earliest <= old_min <= latest_start:
                        same_slot_bonus = 600 * max(1, prio_mult // 2)
                        soft_bonus += same_slot_bonus
                        diff_var = model.NewIntVar(0, max_horizon_end, f"disrupt_{t_idx}_{slot_idx}")
                        model.Add(diff_var >= start_v - old_min).OnlyEnforceIf(assign_var)
                        model.Add(diff_var >= old_min - start_v).OnlyEnforceIf(assign_var)
                        objective_terms.append(-2 * diff_var)

                if soft_bonus > 0:
                    objective_terms.append(soft_bonus * assign_var)

            # Exactly one slot if scheduled, 0 if unscheduled
            if candidate_bools:
                model.Add(sum(candidate_bools) == sched_var)
            else:
                model.Add(sched_var == 0)

            p_weight = self.PRIORITY_WEIGHTS.get(task.priority, 10_000)
            if is_pinned_task:
                p_weight += 50_000_000
            elif slack_mins is not None and slack_mins <= 240:
                p_weight += 1_200_000
            objective_terms.append(p_weight * sched_var)

        # Hard Constraint H1: No overlapping blocks inside any free interval
        for slot_idx, ivs in slot_intervals.items():
            if len(ivs) > 1:
                model.AddNoOverlap(ivs)

        # Daily focus budget cap (enabled only when explicitly requested; by default Plan My Day uses full remaining working hours)
        if enforce_daily_focus_cap and max_daily_focus_minutes > 0:
            for d_key, items_for_day in daily_load_terms.items():
                non_req = [(d, av) for d, av, is_req in items_for_day if not is_req]
                if non_req:
                    model.Add(sum(d * av for d, av in non_req) <= max_daily_focus_minutes)

        # Hard Constraint H4: Dependency Ordering (task cannot start before prerequisite completes + transition buffer)
        for task in ordered_tasks:
            for prereq_id in task.dependencies:
                if prereq_id in task_by_id:
                    model.Add(is_scheduled[task.task_id] <= is_scheduled[prereq_id])
                    model.Add(
                        task_start_var[task.task_id] >= task_end_var[prereq_id] + buf
                    ).OnlyEnforceIf([is_scheduled[task.task_id], is_scheduled[prereq_id]])

        model.Maximize(sum(objective_terms))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = cfg.solver_time_limit_seconds
        # Single-worker + fixed seed guarantees 100% repeatable schedules across identical runs (Spec Rule #8)
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 42
        status_code = solver.Solve(model)
        status_name = solver.StatusName(status_code)

        scheduled_blocks: List[ScheduleBlockSchema] = []
        unscheduled_tasks: List[UnscheduledTaskDetail] = []

        if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            unscheduled_tasks = [
                self._build_unscheduled_detail(
                    t,
                    reason="CP-SAT solver could not find a feasible placement within constraints.",
                    suggestion="Relax deadlines or free up additional focus blocks.",
                )
                for t in ordered_tasks
            ]
            return [], unscheduled_tasks, {
                "solver_engine": "OR-Tools-CP-SAT",
                "solver_status": status_name,
                "hard_constraint_violations": 0,
                "feasibility": "AT_RISK",
            }

        for task in ordered_tasks:
            if solver.Value(is_scheduled[task.task_id]) == 1:
                chosen_slot_idx: Optional[int] = None
                chosen_start_min = 0
                chosen_end_min = 0
                for (tid, s_idx), (a_v, st_v, en_v, _) in assignments.items():
                    if tid == task.task_id and solver.Value(a_v) == 1:
                        chosen_slot_idx = s_idx
                        chosen_start_min = solver.Value(st_v)
                        chosen_end_min = solver.Value(en_v)
                        break

                start_dt = to_dt(chosen_start_min)
                end_dt = to_dt(chosen_end_min)
                locked_flag = task.task_id in pinned_task_ids
                chosen_slot_obj = slot_bounds[chosen_slot_idx][2] if chosen_slot_idx in slot_bounds else None
                in_focus = any(
                    (start_dt.hour * 60 + start_dt.minute) >= fs
                    and (end_dt.hour * 60 + end_dt.minute) <= fe
                    for fs, fe in (focus_windows or [(focus_start_min, focus_end_min)])
                )
                slack_val = task_slack_map.get(task.task_id)

                if locked_flag and task.is_locked:
                    reason_code = "preserved_existing_placement"
                    reason_txt = "Protected user placement kept untouched."
                elif locked_flag:
                    reason_code = "manual_fixed_placement"
                    reason_txt = "Locked to your explicitly requested clock time."
                elif task.dependencies:
                    reason_code = "dependency_order"
                    reason_txt = "Scheduled cleanly after prerequisite tasks with required break."
                elif slack_val is not None and slack_val <= 360:
                    reason_code = "deadline_priority"
                    reason_txt = "Prioritized into an early open slot to finish comfortably before deadline."
                elif task.preferred_window != "any" and chosen_slot_obj and task.preferred_window == chosen_slot_obj.time_of_day:
                    reason_code = "preferred_period_match"
                    reason_txt = f"Placed in your preferred {task.preferred_window} window."
                elif in_focus:
                    reason_code = "energy_match"
                    reason_txt = (
                        "Aligned with your high-focus window for deep work."
                        if task.cognitive_load == "deep_work"
                        else "Aligned with your configured focus window."
                    )
                else:
                    reason_code = "first_feasible_slot"
                    reason_txt = "Placed in the earliest contiguous open slot around your commitments."

                blk_meta: Dict[str, object] = {
                    "cognitive_load": task.cognitive_load,
                    "priority": task.priority,
                    "slot_index": chosen_slot_idx,
                    "solver": "OR-Tools-CP-SAT",
                    "reason_code": reason_code,
                    "reason": reason_txt,
                    "time_mode": task.time_mode,
                }
                if slack_val is not None:
                    blk_meta["slack_minutes"] = slack_val

                scheduled_blocks.append(
                    ScheduleBlockSchema(
                        id=str(uuid.uuid4()),
                        block_type="TASK_SESSION",
                        reference_id=task.task_id,
                        title=task.title,
                        start_at=start_dt,
                        end_at=end_dt,
                        duration_minutes=chosen_end_min - chosen_start_min,
                        is_locked=locked_flag,
                        metadata=blk_meta,
                    )
                )
            else:
                reason = "Insufficient uncommitted capacity within available intervals."
                suggestion = "Consider extending deadline, splitting into 30m sessions, or freeing flexible routines."
                if task.task_id in pinned_task_ids:
                    reason = "Fixed or locked slot overlaps protected commitments, sleep window, or past hours."
                    suggestion = "Adjust the task's fixed time or resolve the overlapping commitment."
                elif task.deadline:
                    reason = f"Could not fit {task.duration_minutes}m before deadline ({task.deadline.strftime('%a %H:%M')})."
                    suggestion = "Extend deadline or break task into smaller sessions."
                elif task.dependencies:
                    reason = "Prerequisite task was unscheduled or left insufficient time before horizon end."
                    suggestion = "Schedule prerequisite task earlier or expand planning window."
                elif cfg.sunday_only_backlog and all(s.is_sunday for s in free_slots) and not task.is_sunday_eligible:
                    reason = "Sunday is reserved exclusively for unfinished Mon-Sat carryover backlog tasks."
                    suggestion = "Schedule this newly created task on Monday through Saturday."
                unscheduled_tasks.append(
                    self._build_unscheduled_detail(task, reason=reason, suggestion=suggestion)
                )

        scheduled_blocks.sort(key=lambda b: b.start_at)
        diagnostics = {
            "solver_engine": "OR-Tools-CP-SAT",
            "solver_status": status_name,
            "objective_value": round(solver.ObjectiveValue(), 2),
            "wall_time_ms": round(solver.WallTime() * 1000, 2),
            "hard_constraint_violations": 0,
            "feasibility": "FEASIBLE" if not unscheduled_tasks else "PARTIAL_OVERFLOW",
        }
        return scheduled_blocks, unscheduled_tasks, diagnostics

    @staticmethod
    def _build_unscheduled_detail(
        task: SchedulingTaskSpec,
        reason: str,
        suggestion: str,
    ) -> UnscheduledTaskDetail:
        return UnscheduledTaskDetail(
            task_id=task.task_id,
            title=task.title,
            estimated_duration=task.duration_minutes,
            priority=task.priority,
            reason=reason,
            suggested_action=suggestion,
        )


ortools_optimizer = ORToolsCPSATScheduler()
