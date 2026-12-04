from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

class RoutineType(str, Enum):
    FIXED = "FIXED"                     # e.g., Class, shift, doctor - protected block
    FLEXIBLE = "FLEXIBLE"               # e.g., Gym, reading - can move within window
    RECURRING_CHORE = "RECURRING_CHORE" # e.g., Daily cleaning, weekly groceries
    APPROXIMATE = "APPROXIMATE"         # e.g., Usually reach home around 4 PM - soft window

class RoutineCategory(str, Enum):
    WAKE_SLEEP = "wake_sleep"
    WORK_STUDY = "work_study"
    COMMUTE = "commute"
    MEAL = "meal"
    CHORE = "chore"
    FITNESS = "fitness"
    BREAK = "break"
    PERSONAL = "personal"

class RoutineItemExtracted(BaseModel):
    name: str = Field(..., description="Descriptive name of the routine")
    category: RoutineCategory = RoutineCategory.PERSONAL
    routine_type: RoutineType = RoutineType.FIXED
    days_of_week: List[int] = Field(
        default_factory=list,
        description="0=Sun, 1=Mon, 2=Tue, 3=Wed, 4=Thu, 5=Fri, 6=Sat. Empty means all days."
    )
    start_time: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="HH:MM format")
    end_time: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="HH:MM format")
    duration_minutes: int = Field(..., gt=0)
    is_protected: bool = True
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    uncertainty_note: Optional[str] = None

class RoutineExtractionRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Natural language routine description")
    timezone: str = "UTC"
    use_ai: bool = False

class RoutineExtractionResponse(BaseModel):
    transcript: str
    extracted_items: List[RoutineItemExtracted]
    follow_up_questions: List[str] = Field(default_factory=list)
    uncertainty_detected: bool = False
    requires_user_confirmation: bool = True
    summary: str

class RoutineItemCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    category: Optional[RoutineCategory] = RoutineCategory.PERSONAL
    routine_type: RoutineType = RoutineType.FIXED
    day_of_week: Optional[int] = Field(default=None, ge=0, le=6)  # None = daily, 0-6 = specific day
    start_time: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end_time: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    flexibility: RoutineType = RoutineType.FIXED
    is_protected: bool = True

    @field_validator("name")
    @classmethod
    def validate_routine_name(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Routine name cannot be blank.")
        return cleaned

class RoutineItemResponse(BaseModel):
    id: str
    user_id: str
    name: str
    day_of_week: Optional[int]
    start_time: str
    end_time: str
    flexibility: str
    is_protected: bool
    model_config = {"from_attributes": True}

class BatchRoutineActivationRequest(BaseModel):
    items: List[RoutineItemCreate]
    replace_existing: bool = True
