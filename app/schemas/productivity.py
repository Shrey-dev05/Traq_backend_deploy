import re
from typing import Optional, Dict, List, Any
from pydantic import BaseModel, Field, field_validator


_CLOCK_RE = re.compile(r"^\s*(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM))?\s*$", re.IGNORECASE)
_VALID_CHRONOTYPES = {"morning", "afternoon", "evening", "early_bird", "night_owl", "balanced"}


def _normalize_hhmm(raw: str) -> str:
    cleaned = (raw or "").strip().upper()
    if not _CLOCK_RE.match(cleaned):
        raise ValueError(f"Invalid HH:MM time format: {raw}")
    is_pm = "PM" in cleaned
    is_am = "AM" in cleaned
    core = cleaned.replace("AM", "").replace("PM", "").strip()
    h_str, m_str = core.split(":")
    h, m = int(h_str), int(m_str)
    if is_pm and h < 12:
        h += 12
    elif is_am and h == 12:
        h = 0
    return f"{h:02d}:{m:02d}"


class FocusWindowBlock(BaseModel):
    start: str = Field(..., min_length=4, max_length=10, description="24-hour HH:MM start time")
    end: str = Field(..., min_length=4, max_length=10, description="24-hour HH:MM end time")
    label: Optional[str] = None

    @field_validator("start", "end")
    @classmethod
    def validate_hhmm(cls, v: str) -> str:
        return _normalize_hhmm(v)

class ProductivityProfileResponse(BaseModel):
    id: str
    user_id: str
    chronotype: str
    energy_peak_start: str
    energy_peak_end: str
    focus_windows: List[FocusWindowBlock] = Field(default_factory=list)
    afternoon_dip_start: str
    afternoon_dip_end: str
    estimation_bias_ratio: float
    deep_work_bias_ratio: float
    shallow_work_bias_ratio: float
    tasks_completed_count: int
    tasks_postponed_count: int
    total_minutes_logged: int
    hourly_completion_heatmap: Dict[str, int]
    accuracy_summary: str

class ProductivityProfileUpdateRequest(BaseModel):
    chronotype: Optional[str] = None
    energy_peak_start: Optional[str] = None
    energy_peak_end: Optional[str] = None
    focus_windows: Optional[List[FocusWindowBlock]] = None
    afternoon_dip_start: Optional[str] = None
    afternoon_dip_end: Optional[str] = None

class CalibratedTaskResponse(BaseModel):
    task_id: str
    title: str
    original_estimated_duration: int
    cognitive_load: str
    calibrated_duration: int
    applied_bias_ratio: float
    recommended_window: str
    reasoning: str

class PostponementDiagnostic(BaseModel):
    task_id: str
    title: str
    carryover_count: int
    original_estimated_duration: int
    cognitive_load: str
    primary_friction_factor: str
    diagnosis_details: str
    available_remedies: List[str]

class PostponementRemedyRequest(BaseModel):
    task_id: str
    remedy_type: str # DECOMPOSE_30M, SHIFT_MORNING_PEAK, DOWNGRADE_PRIORITY

class PostponementRemedyResponse(BaseModel):
    task_id: str
    remedy_applied: str
    status: str
    message: str
    subtask_ids: Optional[List[str]] = None


class ProductivityPredictionsResponse(BaseModel):
    chronotype: str
    energy_peak_window: str
    overall_bias_multiplier: float
    deep_work_bias_multiplier: float
    historical_sample_count: int
    deep_work_sample_count: int
    learned_category_windows: Dict[str, Dict[str, Any]]
    workload_realism: Dict[str, Any]
    accuracy_summary: str


class ProductivityFeedbackRequest(BaseModel):
    feedback_text: str = Field(..., min_length=3, max_length=1500)
    task_id: Optional[str] = None


class ProductivityFeedbackResponse(BaseModel):
    interpretation: Dict[str, Any]
    model_used: str
    personalization_snapshot: ProductivityPredictionsResponse
