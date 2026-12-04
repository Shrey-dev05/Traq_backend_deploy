from __future__ import annotations

import calendar
from datetime import date, datetime, time, timedelta, timezone
import json
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reminder import Reminder, ReminderActionIdempotency
from app.models.task import Task
from app.models.user import User
from app.schemas.reminder import (
    RecurrenceRuleSchema,
    ReminderCompleteRequest,
    ReminderConvertToTaskRequest,
    ReminderConvertToTaskResponse,
    ReminderCreateRequest,
    ReminderDismissRequest,
    ReminderListResponse,
    ReminderResponse,
    ReminderSnoozeRequest,
    ReminderUpdateRequest,
)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_zoneinfo(tz_name: Optional[str]) -> ZoneInfo:
    try:
        return ZoneInfo((tz_name or "").strip() or "Asia/Kolkata")
    except (ZoneInfoNotFoundError, Exception):
        return ZoneInfo("UTC")


def _app_weekday_from_date(d: date) -> int:
    # Python date.weekday(): Mon=0..Sun=6 -> App: Sun=0..Sat=6
    return (d.weekday() + 1) % 7


def _add_months_to_date(
    year: int,
    month: int,
    target_day: int,
    interval_months: int,
    overflow_policy: str,
) -> Optional[date]:
    total_m = (year * 12 + (month - 1)) + interval_months
    next_year = total_m // 12
    next_month = (total_m % 12) + 1
    days_in_month = calendar.monthrange(next_year, next_month)[1]
    if target_day > days_in_month:
        if overflow_policy == "skip":
            return None
        actual_day = days_in_month
    else:
        actual_day = target_day
    return date(next_year, next_month, actual_day)


def compute_next_occurrence(
    current_utc: datetime,
    tz_name: str,
    rule: RecurrenceRuleSchema,
    after_utc: Optional[datetime] = None,
) -> Optional[datetime]:
    """
    Calculate the next recurring occurrence strictly preserving the user's local
    wall-clock time across DST transitions.
    """
    if rule.frequency == "none":
        return None

    tz = _safe_zoneinfo(tz_name)
    cur_utc = _to_utc(current_utc) or datetime.now(timezone.utc)
    floor_utc = _to_utc(after_utc) or cur_utc
    local_cur = cur_utc.astimezone(tz)

    if rule.local_time_hhmm:
        hh, mm = map(int, rule.local_time_hhmm.split(":"))
        wall_time = time(hh, mm)
    else:
        wall_time = time(local_cur.hour, local_cur.minute)

    anchor_date = local_cur.date()
    interval = max(1, int(rule.interval or 1))
    end_d = rule.end_date

    def _to_utc_wall(d: date) -> datetime:
        return datetime.combine(d, wall_time, tzinfo=tz).astimezone(timezone.utc)

    if rule.frequency == "daily":
        step_d = anchor_date
        for _ in range(1095):
            step_d = step_d + timedelta(days=interval)
            if end_d and step_d > end_d:
                return None
            cand = _to_utc_wall(step_d)
            if cand > floor_utc:
                return cand
        return None

    if rule.frequency == "weekly":
        allowed = sorted(set(rule.days_of_week)) if rule.days_of_week else [_app_weekday_from_date(anchor_date)]
        # Walk day-by-day respecting week interval anchored on anchor_date's Sunday week
        anchor_sun = anchor_date - timedelta(days=_app_weekday_from_date(anchor_date))
        step_d = anchor_date
        for _ in range(730):
            step_d = step_d + timedelta(days=1)
            if end_d and step_d > end_d:
                return None
            step_sun = step_d - timedelta(days=_app_weekday_from_date(step_d))
            weeks_elapsed = (step_sun - anchor_sun).days // 7
            if weeks_elapsed % interval != 0:
                continue
            if _app_weekday_from_date(step_d) not in allowed:
                continue
            cand = _to_utc_wall(step_d)
            if cand > floor_utc:
                return cand
        return None

    if rule.frequency == "monthly":
        target_day = rule.day_of_month or anchor_date.day
        cur_y, cur_m = anchor_date.year, anchor_date.month
        for step in range(1, 60):
            cand_date = _add_months_to_date(
                cur_y,
                cur_m,
                target_day,
                step * interval,
                rule.monthly_overflow_policy,
            )
            if cand_date is None:
                continue
            if end_d and cand_date > end_d:
                return None
            cand = _to_utc_wall(cand_date)
            if cand > floor_utc:
                return cand
        return None

    return None


def generate_upcoming_occurrences(
    start_utc: Optional[datetime],
    tz_name: str,
    rule_dict: Optional[Dict[str, Any]],
    horizon_count: int = 6,
    now_utc: Optional[datetime] = None,
) -> List[datetime]:
    if not start_utc:
        return []
    first = _to_utc(start_utc)
    if not first:
        return []
    if not rule_dict or rule_dict.get("frequency", "none") == "none":
        return [first]

    try:
        rule = RecurrenceRuleSchema(**rule_dict)
    except Exception:
        return [first]

    res: List[datetime] = [first]
    cur = first
    ref_now = _to_utc(now_utc) or datetime.now(timezone.utc)
    capped = max(1, min(12, horizon_count))
    while len(res) < capped:
        nxt = compute_next_occurrence(cur, tz_name, rule, after_utc=max(cur, ref_now if len(res) == 1 and cur < ref_now else cur))
        if not nxt or nxt == cur:
            break
        res.append(nxt)
        cur = nxt
    return res


def occurrence_key_for(dt: Optional[datetime]) -> str:
    u = _to_utc(dt)
    if not u:
        return "single"
    return u.strftime("%Y%m%dT%H%M%SZ")


class ReminderService:
    def _effective_status(self, reminder: Reminder, now_utc: datetime) -> Tuple[str, bool]:
        if reminder.status in ("completed", "dismissed", "unscheduled"):
            return reminder.status, False
        due = _to_utc(reminder.snoozed_until if reminder.status == "snoozed" and reminder.snoozed_until else reminder.remind_at)
        if due is None:
            return "unscheduled", False
        if due < now_utc - timedelta(seconds=30):
            return "overdue", True
        return reminder.status, False

    def to_response(self, reminder: Reminder, now_utc: Optional[datetime] = None) -> ReminderResponse:
        ref_now = _to_utc(now_utc) or datetime.now(timezone.utc)
        eff_status, is_overdue = self._effective_status(reminder, ref_now)
        rule_obj = None
        if reminder.recurrence_rule:
            try:
                rule_obj = RecurrenceRuleSchema(**reminder.recurrence_rule)
            except Exception:
                rule_obj = None
        due_dt = _to_utc(
            reminder.snoozed_until if reminder.status == "snoozed" and reminder.snoozed_until else reminder.remind_at
        )
        next_occs = (
            generate_upcoming_occurrences(due_dt, reminder.timezone, reminder.recurrence_rule, horizon_count=6, now_utc=ref_now)
            if eff_status in ("scheduled", "snoozed", "overdue") and due_dt is not None
            else []
        )
        return ReminderResponse(
            id=reminder.id,
            user_id=reminder.user_id,
            title=reminder.title,
            notes=reminder.notes,
            category=reminder.category,
            remind_at=_to_utc(reminder.remind_at),
            timezone=reminder.timezone,
            recurrence_rule=rule_obj,
            status=eff_status,  # type: ignore[arg-type]
            source=reminder.source,  # type: ignore[arg-type]
            contact_reference=reminder.contact_reference,
            location_reference=reminder.location_reference,
            occurrence_key=reminder.occurrence_key,
            snoozed_until=_to_utc(reminder.snoozed_until),
            completed_at=_to_utc(reminder.completed_at),
            dismissed_at=_to_utc(reminder.dismissed_at),
            converted_task_id=reminder.converted_task_id,
            version=reminder.version,
            created_at=_to_utc(reminder.created_at) or ref_now,
            updated_at=_to_utc(reminder.updated_at) or ref_now,
            is_overdue=is_overdue,
            next_occurrences=next_occs,
        )

    async def _check_idempotency(
        self,
        db: AsyncSession,
        user_id: str,
        action_type: str,
        idempotency_key: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        res = await db.execute(
            select(ReminderActionIdempotency)
            .where(
                ReminderActionIdempotency.user_id == user_id,
                ReminderActionIdempotency.action_type == action_type,
                ReminderActionIdempotency.idempotency_key == idempotency_key,
            )
            .limit(1)
        )
        row = res.scalar_one_or_none()
        if not row:
            return None
        try:
            return json.loads(row.response_json)
        except Exception:
            return None

    async def _save_idempotency(
        self,
        db: AsyncSession,
        user_id: str,
        reminder_id: Optional[str],
        action_type: str,
        idempotency_key: Optional[str],
        payload: Dict[str, Any],
    ) -> None:
        if not idempotency_key:
            return
        db.add(
            ReminderActionIdempotency(
                user_id=user_id,
                reminder_id=reminder_id,
                action_type=action_type,
                idempotency_key=idempotency_key,
                response_json=json.dumps(payload, default=str),
            )
        )

    async def _get_owned(self, db: AsyncSession, user_id: str, reminder_id: str) -> Reminder:
        res = await db.execute(
            select(Reminder).where(Reminder.id == reminder_id, Reminder.user_id == user_id).limit(1)
        )
        rem = res.scalar_one_or_none()
        if not rem:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Reminder not found",
            )
        return rem

    async def create_reminder(
        self,
        db: AsyncSession,
        user: User,
        payload: ReminderCreateRequest,
    ) -> ReminderResponse:
        cached = await self._check_idempotency(db, user.id, "create", payload.idempotency_key)
        if cached:
            return ReminderResponse(**cached)

        remind_utc = _to_utc(payload.remind_at)
        rule_dict = (
            payload.recurrence_rule.model_dump(mode="json")
            if payload.recurrence_rule and payload.recurrence_rule.frequency != "none"
            else None
        )
        rem = Reminder(
            user_id=user.id,
            title=payload.title,
            notes=payload.notes.strip() if payload.notes and payload.notes.strip() else None,
            category=payload.category.strip() if payload.category and payload.category.strip() else None,
            remind_at=remind_utc,
            timezone=payload.timezone or user.timezone or "Asia/Kolkata",
            recurrence_rule_json=json.dumps(rule_dict) if rule_dict else None,
            status="scheduled" if remind_utc else "unscheduled",
            source=payload.source,
            contact_reference=payload.contact_reference,
            location_reference=payload.location_reference,
            occurrence_key=occurrence_key_for(remind_utc),
            version=1,
        )
        db.add(rem)
        await db.flush()

        resp = self.to_response(rem)
        await self._save_idempotency(
            db, user.id, rem.id, "create", payload.idempotency_key, resp.model_dump(mode="json")
        )
        await db.commit()
        await db.refresh(rem)
        return self.to_response(rem)

    async def list_reminders(
        self,
        db: AsyncSession,
        user_id: str,
        section: str = "all",
        limit: int = 50,
        offset: int = 0,
    ) -> ReminderListResponse:
        res = await db.execute(
            select(Reminder)
            .where(Reminder.user_id == user_id)
            .order_by(Reminder.remind_at.asc().nullslast(), Reminder.created_at.desc())
        )
        all_rows = list(res.scalars().all())
        now_utc = datetime.now(timezone.utc)
        all_items = [self.to_response(r, now_utc) for r in all_rows]

        counts = {
            "all": len(all_items),
            "upcoming": 0,
            "unscheduled": 0,
            "overdue": 0,
            "completed": 0,
            "dismissed": 0,
        }
        for item in all_items:
            if item.status in ("scheduled", "snoozed"):
                counts["upcoming"] += 1
            elif item.status == "overdue":
                counts["overdue"] += 1
            elif item.status == "unscheduled":
                counts["unscheduled"] += 1
            elif item.status == "completed":
                counts["completed"] += 1
            elif item.status == "dismissed":
                counts["dismissed"] += 1

        if section == "upcoming":
            filtered = [i for i in all_items if i.status in ("scheduled", "snoozed")]
        elif section in ("unscheduled", "overdue", "completed", "dismissed"):
            filtered = [i for i in all_items if i.status == section]
        else:
            filtered = all_items

        # Overdue newest-most-urgent first; upcoming chronologically; unscheduled/completed newest first
        if section == "overdue":
            filtered.sort(key=lambda x: x.remind_at or x.created_at, reverse=True)
        elif section in ("unscheduled", "completed", "dismissed"):
            filtered.sort(key=lambda x: x.updated_at, reverse=True)

        paged = filtered[offset : offset + limit]
        return ReminderListResponse(
            items=paged,
            total=len(filtered),
            limit=limit,
            offset=offset,
            counts=counts,
        )

    async def get_reminder(self, db: AsyncSession, user_id: str, reminder_id: str) -> ReminderResponse:
        rem = await self._get_owned(db, user_id, reminder_id)
        return self.to_response(rem)

    async def update_reminder(
        self,
        db: AsyncSession,
        user_id: str,
        reminder_id: str,
        payload: ReminderUpdateRequest,
    ) -> ReminderResponse:
        rem = await self._get_owned(db, user_id, reminder_id)
        if payload.expected_version is not None and rem.version != payload.expected_version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Reminder version conflict (server v{rem.version}, client v{payload.expected_version}). Refresh before editing.",
            )

        if payload.title is not None:
            rem.title = payload.title
        if payload.notes is not None:
            rem.notes = payload.notes.strip() or None
        if payload.category is not None:
            rem.category = payload.category.strip() or None
        if payload.timezone is not None:
            rem.timezone = payload.timezone
        if payload.contact_reference is not None:
            rem.contact_reference = payload.contact_reference.strip() or None
        if payload.location_reference is not None:
            rem.location_reference = payload.location_reference.strip() or None

        if payload.clear_remind_at:
            rem.remind_at = None
            rem.snoozed_until = None
            rem.status = "unscheduled"
            rem.recurrence_rule_json = None
            rem.occurrence_key = "single"
        elif payload.remind_at is not None:
            rem.remind_at = _to_utc(payload.remind_at)
            rem.snoozed_until = None
            rem.completed_at = None
            rem.dismissed_at = None
            rem.status = "scheduled"
            rem.occurrence_key = occurrence_key_for(rem.remind_at)

        if payload.recurrence_rule is not None:
            if payload.recurrence_rule.frequency == "none":
                rem.recurrence_rule_json = None
            else:
                if rem.remind_at is None:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail="Recurring reminders require a scheduled remind_at date and time.",
                    )
                rem.recurrence_rule_json = json.dumps(payload.recurrence_rule.model_dump(mode="json"))

        if payload.status is not None and not payload.clear_remind_at and payload.remind_at is None:
            if payload.status == "unscheduled":
                rem.status = "unscheduled"
                rem.remind_at = None
                rem.snoozed_until = None
                rem.recurrence_rule_json = None
            elif payload.status == "scheduled":
                if rem.remind_at is None:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail="Cannot mark reminder scheduled without remind_at.",
                    )
                rem.status = "scheduled"
                rem.completed_at = None
                rem.dismissed_at = None

        rem.version += 1
        rem.updated_at = datetime.now(timezone.utc)
        await db.commit()
        await db.refresh(rem)
        return self.to_response(rem)

    async def complete_reminder(
        self,
        db: AsyncSession,
        user_id: str,
        reminder_id: str,
        payload: ReminderCompleteRequest,
    ) -> ReminderResponse:
        cached = await self._check_idempotency(
            db, user_id, f"complete:{reminder_id}", payload.idempotency_key
        )
        if cached:
            return ReminderResponse(**cached)

        rem = await self._get_owned(db, user_id, reminder_id)
        now_utc = datetime.now(timezone.utc)

        if rem.recurrence_rule and not payload.complete_series and rem.remind_at is not None:
            rule_obj = RecurrenceRuleSchema(**rem.recurrence_rule)
            nxt = compute_next_occurrence(rem.remind_at, rem.timezone, rule_obj, after_utc=max(now_utc, _to_utc(rem.remind_at) or now_utc))
            if nxt is not None:
                rem.completed_at = now_utc
                rem.remind_at = nxt
                rem.snoozed_until = None
                rem.status = "scheduled"
                rem.occurrence_key = occurrence_key_for(nxt)
                rem.version += 1
                rem.updated_at = now_utc
                resp = self.to_response(rem, now_utc)
                await self._save_idempotency(
                    db, user_id, rem.id, f"complete:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
                )
                await db.commit()
                await db.refresh(rem)
                return self.to_response(rem, now_utc)

        rem.status = "completed"
        rem.completed_at = rem.completed_at or now_utc
        rem.snoozed_until = None
        rem.version += 1
        rem.updated_at = now_utc
        resp = self.to_response(rem, now_utc)
        await self._save_idempotency(
            db, user_id, rem.id, f"complete:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
        )
        await db.commit()
        await db.refresh(rem)
        return self.to_response(rem, now_utc)

    async def snooze_reminder(
        self,
        db: AsyncSession,
        user_id: str,
        reminder_id: str,
        payload: ReminderSnoozeRequest,
    ) -> ReminderResponse:
        cached = await self._check_idempotency(
            db, user_id, f"snooze:{reminder_id}", payload.idempotency_key
        )
        if cached:
            return ReminderResponse(**cached)

        rem = await self._get_owned(db, user_id, reminder_id)
        if rem.status in ("completed", "dismissed"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot snooze a {rem.status} reminder; reopen it first.",
            )
        now_utc = datetime.now(timezone.utc)
        if payload.snooze_until is not None:
            target_utc = _to_utc(payload.snooze_until)
            if target_utc is None or target_utc <= now_utc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="snooze_until must be in the future",
                )
        else:
            mins = payload.snooze_minutes or 10
            target_utc = now_utc + timedelta(minutes=mins)

        rem.status = "snoozed"
        rem.snoozed_until = target_utc
        rem.remind_at = target_utc
        rem.occurrence_key = occurrence_key_for(target_utc)
        rem.version += 1
        rem.updated_at = now_utc

        resp = self.to_response(rem, now_utc)
        await self._save_idempotency(
            db, user_id, rem.id, f"snooze:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
        )
        await db.commit()
        await db.refresh(rem)
        return self.to_response(rem, now_utc)

    async def dismiss_reminder(
        self,
        db: AsyncSession,
        user_id: str,
        reminder_id: str,
        payload: ReminderDismissRequest,
    ) -> ReminderResponse:
        cached = await self._check_idempotency(
            db, user_id, f"dismiss:{reminder_id}", payload.idempotency_key
        )
        if cached:
            return ReminderResponse(**cached)

        rem = await self._get_owned(db, user_id, reminder_id)
        now_utc = datetime.now(timezone.utc)
        rem.status = "dismissed"
        rem.dismissed_at = rem.dismissed_at or now_utc
        rem.snoozed_until = None
        rem.version += 1
        rem.updated_at = now_utc
        resp = self.to_response(rem, now_utc)
        await self._save_idempotency(
            db, user_id, rem.id, f"dismiss:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
        )
        await db.commit()
        await db.refresh(rem)
        return self.to_response(rem, now_utc)

    async def delete_reminder(self, db: AsyncSession, user_id: str, reminder_id: str) -> None:
        rem = await self._get_owned(db, user_id, reminder_id)
        await db.delete(rem)
        await db.commit()

    async def convert_to_task(
        self,
        db: AsyncSession,
        user: User,
        reminder_id: str,
        payload: ReminderConvertToTaskRequest,
    ) -> ReminderConvertToTaskResponse:
        cached = await self._check_idempotency(
            db, user.id, f"convert:{reminder_id}", payload.idempotency_key
        )
        if cached:
            return ReminderConvertToTaskResponse(**cached)

        rem = await self._get_owned(db, user.id, reminder_id)
        if rem.converted_task_id:
            existing_res = await db.execute(
                select(Task).where(Task.id == rem.converted_task_id, Task.user_id == user.id).limit(1)
            )
            existing_task = existing_res.scalar_one_or_none()
            if existing_task:
                resp = ReminderConvertToTaskResponse(
                    reminder=self.to_response(rem),
                    task_id=existing_task.id,
                    task_title=existing_task.title,
                    already_converted=True,
                    message=f'Already linked to task "{existing_task.title}".',
                )
                await self._save_idempotency(
                    db, user.id, rem.id, f"convert:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
                )
                await db.commit()
                return resp

        valid_cats = {"work", "study", "health", "personal", "chore", "creative"}
        cat = rem.category.lower() if rem.category and rem.category.lower() in valid_cats else "personal"
        desc_parts: List[str] = []
        if rem.notes:
            desc_parts.append(rem.notes)
        if rem.location_reference:
            desc_parts.append(f"Location: {rem.location_reference}")
        if rem.contact_reference:
            desc_parts.append(f"Contact: {rem.contact_reference}")
        desc = "\n".join(desc_parts) if desc_parts else None

        # Explicitly create inbox Task without allocating calendar ScheduleBlocks
        new_task = Task(
            user_id=user.id,
            title=rem.title[:255],
            description=desc,
            category=cat,
            priority=payload.priority,
            cognitive_load="medium",
            estimated_duration=payload.estimated_duration,
            remaining_effort=payload.estimated_duration,
            deadline=_to_utc(rem.remind_at),
            splittable=False,
            min_session_duration=min(30, payload.estimated_duration),
            preferred_window="any",
            status="inbox",
        )
        db.add(new_task)
        await db.flush()

        rem.converted_task_id = new_task.id
        rem.version += 1
        rem.updated_at = datetime.now(timezone.utc)

        resp = ReminderConvertToTaskResponse(
            reminder=self.to_response(rem),
            task_id=new_task.id,
            task_title=new_task.title,
            already_converted=False,
            message=f'Converted reminder "{rem.title}" into an inbox task.',
        )
        await self._save_idempotency(
            db, user.id, rem.id, f"convert:{reminder_id}", payload.idempotency_key, resp.model_dump(mode="json")
        )
        await db.commit()
        await db.refresh(rem)
        resp.reminder = self.to_response(rem)
        return resp


reminder_service = ReminderService()
