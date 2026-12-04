from datetime import date, datetime, timezone
import re
from typing import Dict, List, Literal, Optional
from zoneinfo import available_timezones

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_VALID_TIMEZONES = available_timezones()

ReminderStatus = Literal["unscheduled", "scheduled", "snoozed", "completed", "dismissed", "overdue"]
ReminderSource = Literal["manual", "text", "voice"]
ReminderFilterSection = Literal["all", "upcoming", "unscheduled", "overdue", "completed", "dismissed"]
RecurrenceFrequency = Literal["none", "daily", "weekly", "monthly"]
MonthlyOverflowPolicy = Literal["last_day", "skip"]


def _ensure_utc(v: Optional[datetime]) -> Optional[datetime]:
    if v is None:
        return None
    if v.tzinfo is None:
        return v.replace(tzinfo=timezone.utc)
    return v.astimezone(timezone.utc)


def _validate_tz(tz: Optional[str]) -> str:
    cleaned = (tz or "").strip() or "Asia/Kolkata"
    if cleaned not in _VALID_TIMEZONES:
        raise ValueError(f"Unknown IANA timezone: {cleaned}")
    return cleaned


class RecurrenceRuleSchema(BaseModel):
    frequency: RecurrenceFrequency = "none"
    interval: int = Field(default=1, ge=1, le=52)
    days_of_week: List[int] = Field(
        default_factory=list,
        description="0=Sunday .. 6=Saturday",
    )
    day_of_month: Optional[int] = Field(default=None, ge=1, le=31)
    monthly_overflow_policy: MonthlyOverflowPolicy = "last_day"
    local_time_hhmm: Optional[str] = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end_date: Optional[date] = None

    @field_validator("days_of_week")
    @classmethod
    def _validate_days(cls, v: List[int]) -> List[int]:
        deduped = sorted(set(v))
        for d in deduped:
            if d < 0 or d > 6:
                raise ValueError("days_of_week values must be in range 0..6 (Sunday..Saturday)")
        return deduped


class ReminderCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    notes: Optional[str] = Field(default=None, max_length=2000)
    category: Optional[str] = Field(default=None, max_length=64)
    remind_at: Optional[datetime] = None
    timezone: str = Field(default="Asia/Kolkata", max_length=64)
    recurrence_rule: Optional[RecurrenceRuleSchema] = None
    source: ReminderSource = "manual"
    contact_reference: Optional[str] = Field(default=None, max_length=120)
    location_reference: Optional[str] = Field(default=None, max_length=160)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)

    @field_validator("title")
    @classmethod
    def _non_blank_title(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Reminder title cannot be blank")
        return clean

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, v: str) -> str:
        return _validate_tz(v)

    @model_validator(mode="after")
    def _validate_recurrence_requires_time(self):
        if self.recurrence_rule and self.recurrence_rule.frequency != "none" and self.remind_at is None:
            raise ValueError("Recurring reminders must include an initial remind_at date/time")
        return self


class ReminderUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    notes: Optional[str] = Field(default=None, max_length=2000)
    category: Optional[str] = Field(default=None, max_length=64)
    remind_at: Optional[datetime] = None
    clear_remind_at: bool = False
    timezone: Optional[str] = Field(default=None, max_length=64)
    recurrence_rule: Optional[RecurrenceRuleSchema] = None
    status: Optional[Literal["unscheduled", "scheduled"]] = None
    contact_reference: Optional[str] = Field(default=None, max_length=120)
    location_reference: Optional[str] = Field(default=None, max_length=160)
    expected_version: Optional[int] = Field(default=None, ge=1)

    @field_validator("title")
    @classmethod
    def _non_blank_title(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Reminder title cannot be blank")
        return clean

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, v: Optional[str]) -> Optional[str]:
        return _validate_tz(v) if v is not None else None


class ReminderSnoozeRequest(BaseModel):
    snooze_minutes: Optional[int] = Field(default=None, ge=1, le=10080)
    snooze_until: Optional[datetime] = None
    idempotency_key: Optional[str] = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _check_snooze_target(self):
        if self.snooze_minutes is None and self.snooze_until is None:
            self.snooze_minutes = 10
        return self


class ReminderCompleteRequest(BaseModel):
    complete_series: bool = False
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class ReminderDismissRequest(BaseModel):
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class ReminderConvertToTaskRequest(BaseModel):
    estimated_duration: int = Field(default=30, ge=15, le=720)
    priority: Literal["P1", "P2", "P3", "P4"] = "P2"
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class ReminderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    title: str
    notes: Optional[str] = None
    category: Optional[str] = None
    remind_at: Optional[datetime] = None
    timezone: str
    recurrence_rule: Optional[RecurrenceRuleSchema] = None
    status: ReminderStatus
    source: ReminderSource
    contact_reference: Optional[str] = None
    location_reference: Optional[str] = None
    occurrence_key: Optional[str] = None
    snoozed_until: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    dismissed_at: Optional[datetime] = None
    converted_task_id: Optional[str] = None
    version: int
    created_at: datetime
    updated_at: datetime
    is_overdue: bool = False
    next_occurrences: List[datetime] = Field(default_factory=list)

    @field_validator(
        "remind_at",
        "snoozed_until",
        "completed_at",
        "dismissed_at",
        "created_at",
        "updated_at",
        mode="after",
    )
    @classmethod
    def _norm_utc_ts(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _ensure_utc(v)

    @field_validator("next_occurrences", mode="after")
    @classmethod
    def _norm_utc_occ(cls, v: List[datetime]) -> List[datetime]:
        return [_ensure_utc(dt) for dt in (v or []) if dt is not None]  # type: ignore[misc]


class ReminderListResponse(BaseModel):
    items: List[ReminderResponse]
    total: int
    limit: int
    offset: int
    counts: Dict[str, int] = Field(default_factory=dict)


class ReminderConvertToTaskResponse(BaseModel):
    reminder: ReminderResponse
    task_id: str
    task_title: str
    already_converted: bool = False
    message: str


class ReminderParseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    timezone: Optional[str] = Field(default=None, max_length=64)
    reference_datetime: Optional[datetime] = None
    morning_default_hhmm: Optional[str] = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")

    @field_validator("text")
    @classmethod
    def _non_blank_text(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Reminder text cannot be empty")
        return clean

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, v: Optional[str]) -> Optional[str]:
        return _validate_tz(v) if v is not None else None


class ReminderParseProposal(BaseModel):
    title: str
    notes: Optional[str] = None
    category: Optional[str] = None
    remind_at: Optional[datetime] = None
    timezone: str
    recurrence: Optional[RecurrenceRuleSchema] = None
    contact_reference: Optional[str] = None
    location_reference: Optional[str] = None
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    source: ReminderSource = "text"
    transcript: Optional[str] = None
    english_transcript: Optional[str] = None
    detected_language: Optional[str] = None
    model_used: str = "deterministic"

    @field_validator("remind_at", mode="after")
    @classmethod
    def _norm_utc_remind_at(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _ensure_utc(v)


class DeviceRegisterRequest(BaseModel):
    device_id: str = Field(..., min_length=3, max_length=128)
    platform: Literal["android", "ios", "web"] = "android"
    expo_push_token: Optional[str] = Field(default=None, max_length=255)

    @field_validator("expo_push_token")
    @classmethod
    def _validate_push_token(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            return None
        if not re.match(r"^(ExponentPushToken|ExpoPushToken)\[.+\]$", clean):
            raise ValueError("Invalid Expo push token format")
        return clean


class DeviceRegisterResponse(BaseModel):
    id: str
    device_id: str
    platform: str
    has_push_token: bool
    is_active: bool
    last_seen_at: datetime

    @field_validator("last_seen_at", mode="after")
    @classmethod
    def _norm_last_seen(cls, v: datetime) -> datetime:
        return _ensure_utc(v)  # type: ignore[return-value]


class ReminderDeliverySyncEntry(BaseModel):
    occurrence_key: str = Field(..., min_length=1, max_length=128)
    local_notification_id: Optional[str] = Field(default=None, max_length=160)
    scheduled_for: Optional[datetime] = None
    delivery_status: Literal["scheduled", "cancelled", "delivered", "failed"] = "scheduled"


class ReminderDeliverySyncRequest(BaseModel):
    device_id: str = Field(..., min_length=3, max_length=128)
    entries: List[ReminderDeliverySyncEntry] = Field(default_factory=list, max_length=24)
