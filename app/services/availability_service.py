from datetime import datetime, date, time, timedelta, timezone
from typing import List, Tuple, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.user import User, UserPreference
from app.models.routine import RoutineItem
from app.models.commitment import Commitment
from app.models.schedule import Schedule, ScheduleBlock
from app.models.task import Task, TaskSession
from app.models.buffer import BufferSlot
from app.schemas.availability import (
    TimeInterval,
    DayCapacity,
    AvailabilityResponse,
)

class AvailabilityEngine:
    """
    Interval-based mathematical availability and capacity engine.
    Merges overlapping commitments, routines, and sleep windows,
    guaranteeing zero double-counting while preserving mandatory recovery buffers.
    """

    @staticmethod
    def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Merges overlapping or touching intervals [start, end) expressed in minutes from midnight.
        Returns a sorted, disjoint list of occupied intervals.
        """
        if not intervals:
            return []
        
        # Sort intervals primarily by start, then by end
        sorted_intervals = sorted(intervals, key=lambda x: (x[0], x[1]))
        merged: List[Tuple[int, int]] = [sorted_intervals[0]]

        for current_start, current_end in sorted_intervals[1:]:
            last_start, last_end = merged[-1]
            if current_start <= last_end:
                # Overlap or contiguous: merge
                merged[-1] = (last_start, max(last_end, current_end))
            else:
                merged.append((current_start, current_end))

        return merged

    @staticmethod
    def invert_intervals(occupied: List[Tuple[int, int]], day_start: int = 0, day_end: int = 1440) -> List[Tuple[int, int]]:
        """
        Computes the complement (free intervals) of occupied intervals within [day_start, day_end].
        """
        free: List[Tuple[int, int]] = []
        cursor = day_start

        for start, end in occupied:
            # Bound within day
            clamped_start = max(day_start, min(day_end, start))
            clamped_end = max(day_start, min(day_end, end))

            if clamped_start > cursor:
                free.append((cursor, clamped_start))
            cursor = max(cursor, clamped_end)

        if cursor < day_end:
            free.append((cursor, day_end))

        return free

    @staticmethod
    def time_to_minutes(time_str: str) -> int:
        cleaned = (time_str or "00:00").strip().replace(".", ":")
        upper = cleaned.upper()
        is_pm = "PM" in upper
        is_am = "AM" in upper
        core = upper.replace("AM", "").replace("PM", "").strip()
        parts = core.split(":")
        try:
            h = max(0, min(23, int(parts[0])))
            m = max(0, min(59, int(parts[1]))) if len(parts) > 1 else 0
            if is_pm and h < 12:
                h += 12
            elif is_am and h == 12:
                h = 0
            return h * 60 + m
        except (ValueError, IndexError):
            return 0

    @staticmethod
    def minutes_to_time(minutes: int) -> str:
        h = (minutes // 60) % 24
        m = minutes % 60
        return f"{h:02d}:{m:02d}"

    def _compute_day_from_loaded(
        self,
        target_date: date,
        prefs: Optional[UserPreference],
        routines: List[RoutineItem],
        commitments: List[Commitment],
        sessions: List[TaskSession],
        scheduled_task_blocks: Optional[List[ScheduleBlock]] = None,
    ) -> DayCapacity:
        sleep_start = prefs.default_sleep_start if prefs else "23:00"
        sleep_end = prefs.default_sleep_end if prefs else "07:00"
        max_focus = prefs.max_daily_focus_minutes if prefs else 360
        transition_mins = prefs.min_break_between_tasks if prefs else 15

        occupied_intervals: List[Tuple[int, int]] = []
        sleep_start_mins = self.time_to_minutes(sleep_start)
        sleep_end_mins = self.time_to_minutes(sleep_end)

        if sleep_start_mins > sleep_end_mins:
            occupied_intervals.append((0, sleep_end_mins))
            occupied_intervals.append((sleep_start_mins, 1440))
            total_sleep_mins = sleep_end_mins + (1440 - sleep_start_mins)
        else:
            occupied_intervals.append((sleep_start_mins, sleep_end_mins))
            total_sleep_mins = sleep_end_mins - sleep_start_mins

        iso_weekday = target_date.weekday()
        app_weekday = (iso_weekday + 1) % 7
        prev_app_weekday = (app_weekday - 1) % 7

        for r in routines:
            s_mins = self.time_to_minutes(r.start_time)
            e_mins = self.time_to_minutes(r.end_time)
            buf = transition_mins if r.is_protected else 0
            if e_mins > s_mins:
                if r.day_of_week is None or r.day_of_week == app_weekday:
                    occupied_intervals.append((max(0, s_mins - buf), min(1440, e_mins + buf)))
            elif e_mins < s_mins:
                # Overnight / cross-midnight routine (e.g. 22:00 -> 02:00)
                if r.day_of_week is None or r.day_of_week == app_weekday:
                    occupied_intervals.append((max(0, s_mins - buf), 1440))
                if r.day_of_week is None or r.day_of_week == prev_app_weekday:
                    occupied_intervals.append((0, min(1440, e_mins + buf)))

        day_start_dt = datetime.combine(target_date, time.min, tzinfo=timezone.utc)
        day_end_dt = day_start_dt + timedelta(days=1)

        for c in commitments:
            c_start = c.start_at if c.start_at.tzinfo else c.start_at.replace(tzinfo=timezone.utc)
            c_end = c.end_at if c.end_at.tzinfo else c.end_at.replace(tzinfo=timezone.utc)
            if c_start < day_end_dt and c_end > day_start_dt:
                start_mins = max(0, int((max(c_start, day_start_dt) - day_start_dt).total_seconds() // 60))
                end_mins = min(1440, int((min(c_end, day_end_dt) - day_start_dt).total_seconds() // 60))
                if end_mins > start_mins:
                    occupied_intervals.append((max(0, start_mins - transition_mins), min(1440, end_mins + transition_mins)))

        task_occupied_intervals: List[Tuple[int, int]] = []
        occupied_task_refs: set[str] = set()
        for blk in scheduled_task_blocks or []:
            if blk.block_type != "TASK_SESSION":
                continue
            b_start = blk.start_at if blk.start_at.tzinfo else blk.start_at.replace(tzinfo=timezone.utc)
            b_end = blk.end_at if blk.end_at.tzinfo else blk.end_at.replace(tzinfo=timezone.utc)
            if b_start < day_end_dt and b_end > day_start_dt:
                start_mins = max(0, int((max(b_start, day_start_dt) - day_start_dt).total_seconds() // 60))
                end_mins = min(1440, int((min(b_end, day_end_dt) - day_start_dt).total_seconds() // 60))
                if end_mins > start_mins:
                    task_occupied_intervals.append((start_mins, end_mins))
                    occupied_task_refs.add(blk.reference_id or blk.id)

        for s in sessions:
            s_start = s.planned_start_at if s.planned_start_at.tzinfo else s.planned_start_at.replace(tzinfo=timezone.utc)
            s_end = s.planned_end_at if s.planned_end_at.tzinfo else s.planned_end_at.replace(tzinfo=timezone.utc)
            if s_start < day_end_dt and s_end > day_start_dt:
                start_mins = max(0, int((max(s_start, day_start_dt) - day_start_dt).total_seconds() // 60))
                end_mins = min(1440, int((min(s_end, day_end_dt) - day_start_dt).total_seconds() // 60))
                if end_mins > start_mins:
                    task_occupied_intervals.append((start_mins, end_mins))
                    occupied_task_refs.add(s.task_id or s.id)

        merged_occupied = self.merge_intervals(occupied_intervals)
        total_committed_mins = sum(end - start for start, end in merged_occupied)
        raw_free_blocks = self.invert_intervals(merged_occupied)
        raw_free_mins = sum(end - start for start, end in raw_free_blocks)
        reserved_buffer_mins = min(60, max(0, raw_free_mins - 60))
        is_sunday = (app_weekday == 0)
        usable_work_mins = max(0, min(raw_free_mins - reserved_buffer_mins, max_focus))
        merged_task_intervals = self.merge_intervals(task_occupied_intervals)
        occupied_task_mins = sum(end - start for start, end in merged_task_intervals)
        remaining_usable_mins = max(0, usable_work_mins - occupied_task_mins)
        occupied_task_count = len(occupied_task_refs)

        free_intervals_pydantic: List[TimeInterval] = []
        for s_min, e_min in raw_free_blocks:
            dur = e_min - s_min
            if dur >= 15:
                free_intervals_pydantic.append(
                    TimeInterval(
                        start_at=day_start_dt + timedelta(minutes=s_min),
                        end_at=day_start_dt + timedelta(minutes=e_min),
                        duration_minutes=dur,
                        is_usable_work=dur >= 30,
                        buffer_type=None,
                    )
                )

        hrs = remaining_usable_mins // 60
        rem_m = remaining_usable_mins % 60
        if is_sunday:
            explainable_summary = f"{hrs}h {rem_m}m of Sunday capacity reserved exclusively for weekly backlog catch-up."
        elif occupied_task_mins > 0:
            occ_h, occ_m = divmod(occupied_task_mins, 60)
            explainable_summary = (
                f"{hrs}h {rem_m}m of usable focus time left today ({occ_h}h {occ_m}m occupied by {occupied_task_count} task(s))."
            )
        else:
            explainable_summary = f"{hrs} hours {rem_m} minutes of usable capacity remain today."

        return DayCapacity(
            target_date=target_date,
            raw_free_minutes=raw_free_mins,
            reserved_buffer_minutes=reserved_buffer_mins,
            usable_work_minutes=usable_work_mins,
            occupied_task_minutes=occupied_task_mins,
            remaining_usable_minutes=remaining_usable_mins,
            occupied_task_count=occupied_task_count,
            sleep_minutes=total_sleep_mins,
            committed_minutes=total_committed_mins,
            free_intervals=free_intervals_pydantic,
            explainable_summary=explainable_summary,
        )

    async def _load_confirmed_task_blocks(
        self,
        db: AsyncSession,
        user_id: str,
        range_start_dt: datetime,
        range_end_dt: datetime,
    ) -> List[ScheduleBlock]:
        sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user_id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc(), Schedule.created_at.desc())
            .limit(1)
        )
        confirmed = sched_res.scalar_one_or_none()
        if not confirmed:
            return []

        active_res = await db.execute(
            select(Task.id).where(
                Task.user_id == user_id,
                Task.status.in_(["inbox", "scheduled", "in_progress", "partially_completed"]),
            )
        )
        active_ids = {row[0] for row in active_res.all()}

        blk_res = await db.execute(
            select(ScheduleBlock).where(
                ScheduleBlock.schedule_id == confirmed.id,
                ScheduleBlock.block_type == "TASK_SESSION",
                ScheduleBlock.start_at < range_end_dt,
                ScheduleBlock.end_at > range_start_dt,
            )
        )
        return [
            blk for blk in blk_res.scalars().all()
            if not blk.reference_id or blk.reference_id in active_ids
        ]

    async def calculate_day_capacity(
        self,
        db: AsyncSession,
        user: User,
        target_date: date
    ) -> DayCapacity:
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()

        iso_weekday = target_date.weekday()
        app_weekday = (iso_weekday + 1) % 7
        prev_app_weekday = (app_weekday - 1) % 7
        routine_res = await db.execute(
            select(RoutineItem).where(
                RoutineItem.user_id == user.id,
                (RoutineItem.day_of_week == app_weekday)
                | (RoutineItem.day_of_week == prev_app_weekday)
                | (RoutineItem.day_of_week.is_(None)),
            )
        )
        routines = list(routine_res.scalars().all())

        day_start_dt = datetime.combine(target_date, time.min, tzinfo=timezone.utc)
        day_end_dt = day_start_dt + timedelta(days=1)

        commitments_res = await db.execute(
            select(Commitment).where(
                Commitment.user_id == user.id,
                Commitment.start_at < day_end_dt,
                Commitment.end_at > day_start_dt,
            )
        )
        commitments = list(commitments_res.scalars().all())

        sessions_res = await db.execute(
            select(TaskSession).where(
                TaskSession.user_id == user.id,
                TaskSession.planned_start_at < day_end_dt,
                TaskSession.planned_end_at > day_start_dt,
                TaskSession.status.in_(["scheduled", "active", "completed"]),
            )
        )
        sessions = list(sessions_res.scalars().all())
        scheduled_blocks = await self._load_confirmed_task_blocks(
            db=db, user_id=user.id, range_start_dt=day_start_dt, range_end_dt=day_end_dt
        )

        return self._compute_day_from_loaded(
            target_date=target_date,
            prefs=prefs,
            routines=routines,
            commitments=commitments,
            sessions=sessions,
            scheduled_task_blocks=scheduled_blocks,
        )

    async def calculate_range_availability(
        self,
        db: AsyncSession,
        user: User,
        start_date: date,
        end_date: date
    ) -> AvailabilityResponse:
        # Single batch load across [start_date, end_date] reduces N*4 SQL round-trips to 4 queries total
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()

        routine_res = await db.execute(select(RoutineItem).where(RoutineItem.user_id == user.id))
        routines = list(routine_res.scalars().all())

        range_start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        range_end_dt = datetime.combine(end_date + timedelta(days=1), time.min, tzinfo=timezone.utc)

        commitments_res = await db.execute(
            select(Commitment).where(
                Commitment.user_id == user.id,
                Commitment.start_at < range_end_dt,
                Commitment.end_at > range_start_dt,
            )
        )
        commitments = list(commitments_res.scalars().all())

        sessions_res = await db.execute(
            select(TaskSession).where(
                TaskSession.user_id == user.id,
                TaskSession.planned_start_at < range_end_dt,
                TaskSession.planned_end_at > range_start_dt,
                TaskSession.status.in_(["scheduled", "active", "completed"]),
            )
        )
        sessions = list(sessions_res.scalars().all())
        scheduled_blocks = await self._load_confirmed_task_blocks(
            db=db, user_id=user.id, range_start_dt=range_start_dt, range_end_dt=range_end_dt
        )

        days: List[DayCapacity] = []
        cur_date = start_date
        while cur_date <= end_date:
            days.append(
                self._compute_day_from_loaded(
                    target_date=cur_date,
                    prefs=prefs,
                    routines=routines,
                    commitments=commitments,
                    sessions=sessions,
                    scheduled_task_blocks=scheduled_blocks,
                )
            )
            cur_date += timedelta(days=1)

        total_raw = sum(d.raw_free_minutes for d in days)
        total_buf = sum(d.reserved_buffer_minutes for d in days)
        total_usable = sum(d.usable_work_minutes for d in days)

        return AvailabilityResponse(
            start_date=start_date,
            end_date=end_date,
            days=days,
            total_raw_free_minutes=total_raw,
            total_reserved_buffer_minutes=total_buf,
            total_usable_work_minutes=total_usable,
        )

availability_engine = AvailabilityEngine()
