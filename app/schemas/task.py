from enum import Enum
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class TaskCategory(str, Enum):
    WORK = "work"
    STUDY = "study"
    HEALTH = "health"
    PERSONAL = "personal"
    CHORE = "chore"
    CREATIVE = "creative"

class TaskPriority(str, Enum):
    P1 = "P1"  # Urgent & Important
    P2 = "P2"  # Important
    P3 = "P3"  # Standard
    P4 = "P4"  # Low

class CognitiveLoad(str, Enum):
    DEEP_WORK = "deep_work"
    MEDIUM = "medium"
    LIGHT = "light"
    RESTORATIVE = "restorative"

class TaskStatus(str, Enum):
    INBOX = "inbox"
    SCHEDULED = "scheduled"
    IN_PROGRESS = "in_progress"
    PARTIALLY_COMPLETED = "partially_completed"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"

class PreferredWindow(str, Enum):
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    ANY = "any"

class TaskChecklistItem(BaseModel):
    id: str = ""
    title: str = Field(..., min_length=1, max_length=255)
    is_completed: bool = False

class TaskSubtaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)

    @field_validator("title")
    @classmethod
    def validate_subtask_title(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Subtask title cannot be blank.")
        return cleaned

class TaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    category: TaskCategory = TaskCategory.WORK
    priority: TaskPriority = TaskPriority.P3
    cognitive_load: CognitiveLoad = CognitiveLoad.MEDIUM
    estimated_duration: int = Field(..., gt=0, le=1440, description="Duration in minutes (10 - 1440)")
    deadline: Optional[datetime] = None
    splittable: bool = True
    min_session_duration: int = Field(default=30, ge=15, le=240)
    preferred_window: PreferredWindow = PreferredWindow.ANY
    dependencies: List[str] = Field(default_factory=list)
    subtasks: List[TaskChecklistItem] = Field(default_factory=list)
    idempotency_key: Optional[str] = Field(default=None, max_length=64)

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Task title cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def clamp_min_session_to_duration(self):
        if self.min_session_duration > self.estimated_duration:
            self.min_session_duration = max(15, min(240, self.estimated_duration))
        return self

class TaskUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = None
    category: Optional[TaskCategory] = None
    priority: Optional[TaskPriority] = None
    cognitive_load: Optional[CognitiveLoad] = None
    estimated_duration: Optional[int] = Field(default=None, gt=0, le=1440)
    remaining_effort: Optional[int] = Field(default=None, ge=0, le=1440)
    deadline: Optional[datetime] = None
    splittable: Optional[bool] = None
    min_session_duration: Optional[int] = Field(default=None, ge=15, le=240)
    preferred_window: Optional[PreferredWindow] = None
    dependencies: Optional[List[str]] = None
    subtasks: Optional[List[TaskChecklistItem]] = None
    status: Optional[TaskStatus] = None

    @field_validator("title")
    @classmethod
    def validate_optional_title(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Task title cannot be blank.")
        return cleaned

class TaskResponse(BaseModel):
    id: str
    user_id: str
    title: str
    description: Optional[str] = None
    category: TaskCategory
    priority: TaskPriority
    cognitive_load: CognitiveLoad
    estimated_duration: int
    remaining_effort: int
    deadline: Optional[datetime] = None
    splittable: bool
    min_session_duration: int
    preferred_window: PreferredWindow
    dependencies: List[str]
    subtasks: List[TaskChecklistItem] = Field(default_factory=list)
    status: TaskStatus
    postponement_count: int
    created_at: datetime
    completed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

class TaskExtractionRequest(BaseModel):
    text: str = Field(..., min_length=2)
    reference_datetime: Optional[datetime] = None
    use_ai: bool = False

class TaskExtractedAttributes(BaseModel):
    title: str
    description: Optional[str] = None
    category: TaskCategory
    priority: TaskPriority
    cognitive_load: CognitiveLoad
    estimated_duration: int
    deadline: Optional[datetime] = None
    preferred_window: PreferredWindow
    confidence: float = 1.0
    unknown_fields: List[str] = Field(default_factory=list)

class SubtaskItem(BaseModel):
    title: str
    duration_minutes: int
    cognitive_load: CognitiveLoad = CognitiveLoad.MEDIUM
    preferred_window: PreferredWindow = PreferredWindow.ANY
    prerequisite_index: Optional[int] = None  # Index of prerequisite subtask

class TaskBreakdownResponse(BaseModel):
    parent_task_id: str
    parent_title: str
    parent_duration: int
    suggested_subtasks: List[SubtaskItem]
    reasoning: str
    requires_user_approval: bool = True
