from datetime import datetime, date, timezone
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator


def _ensure_utc(v: Optional[datetime]) -> Optional[datetime]:
    if v is None:
        return None
    if v.tzinfo is None:
        return v.replace(tzinfo=timezone.utc)
    return v.astimezone(timezone.utc)

class BlockType(str):
    TASK_SESSION = "TASK_SESSION"
    COMMITMENT = "COMMITMENT"
    ROUTINE = "ROUTINE"
    BUFFER = "BUFFER"
    PROTECTED_SLEEP = "PROTECTED_SLEEP"

class ScheduleBlockSchema(BaseModel):
    id: str
    block_type: str
    reference_id: Optional[str] = None
    title: str
    start_at: datetime
    end_at: datetime
    duration_minutes: int
    is_locked: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("start_at", "end_at", mode="after")
    @classmethod
    def _norm_utc_bounds(cls, v: datetime) -> datetime:
        return _ensure_utc(v)  # type: ignore[return-value]

class UnscheduledTaskDetail(BaseModel):
    task_id: str
    title: str
    estimated_duration: int
    priority: str
    reason: str
    suggested_action: str

class ScheduleGenerationRequest(BaseModel):
    start_date: date = Field(default_factory=date.today)
    end_date: Optional[date] = None
    apply_minimum_disruption: bool = False
    current_time_hhmm: Optional[str] = None
    respect_current_time: bool = True
    focus_start_hhmm: Optional[str] = None
    focus_end_hhmm: Optional[str] = None
    work_start_hhmm: Optional[str] = None
    work_end_hhmm: Optional[str] = None
    enforce_daily_focus_cap: bool = False

class ConflictSlotCandidate(BaseModel):
    target_date: str
    start_at: datetime
    end_at: datetime
    start_time_12h: str
    end_time_12h: str
    label: str
    score: float
    reason: str

    @field_validator("start_at", "end_at", mode="after")
    @classmethod
    def _norm_utc_slot(cls, v: datetime) -> datetime:
        return _ensure_utc(v)  # type: ignore[return-value]


class DisplacedTaskPlan(BaseModel):
    task_id: str
    task_title: str
    priority: str
    duration_minutes: int
    deadline: Optional[datetime] = None
    original_start_at: datetime
    original_end_at: datetime
    original_time_12h: str
    overlapping_with_title: str
    confidence: Literal["high", "ambiguous", "none"]
    resolution_mode: Literal["auto_rescheduled", "user_choice_required", "no_slot_found"]
    recommended_slot: Optional[ConflictSlotCandidate] = None
    alternative_slots: List[ConflictSlotCandidate] = Field(default_factory=list)
    chosen_slot: Optional[ConflictSlotCandidate] = None
    question: Optional[str] = None

    @field_validator("original_start_at", "original_end_at", "deadline", mode="after")
    @classmethod
    def _norm_utc_displaced(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _ensure_utc(v)


class ConflictResolutionPlan(BaseModel):
    has_conflicts: bool
    requires_user_choice: bool
    incoming_summary: str
    explanation: str
    displaced_tasks: List[DisplacedTaskPlan] = Field(default_factory=list)
    rescheduled_blocks: List[ScheduleBlockSchema] = Field(default_factory=list)


class ScheduleProposalResponse(BaseModel):
    schedule_id: str
    version_number: int
    status: str
    start_date: date
    end_date: date
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    scheduled_task_count: int
    unscheduled_task_count: int
    blocks: List[ScheduleBlockSchema]
    unscheduled_tasks: List[UnscheduledTaskDetail]
    objective_diagnostics: Dict[str, Any] = Field(default_factory=dict)
    validation_status: str = "VALID"
    committed: bool = True
    requires_user_choice: bool = False
    conflict_resolution: Optional[ConflictResolutionPlan] = None

class ScheduleConfirmationResponse(BaseModel):
    schedule_id: str
    version_number: int
    status: str
    message: str
