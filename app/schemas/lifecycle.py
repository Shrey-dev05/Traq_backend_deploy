from enum import Enum
from datetime import datetime, date
from typing import Optional, List
from pydantic import BaseModel, Field

class SessionCompletionState(str, Enum):
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    MISSED = "MISSED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"

class ProgressDestination(str, Enum):
    RESOLVED = "RESOLVED"
    DAILY_BUFFER = "DAILY_BUFFER"
    TASK_MEMORY_BACKLOG = "TASK_MEMORY_BACKLOG"
    BLOCKED_QUEUE = "BLOCKED_QUEUE"
    CANCELLED = "CANCELLED"

class TaskProgressUpdateRequest(BaseModel):
    session_id: Optional[str] = None
    completion_state: SessionCompletionState
    remaining_duration_minutes: Optional[int] = Field(None, ge=0)
    actual_duration_minutes: Optional[int] = Field(None, ge=0)
    blocker_reason: Optional[str] = None
    session_notes: Optional[str] = None

class TaskProgressResponse(BaseModel):
    task_id: str
    title: str
    status: str
    remaining_effort: int
    completion_state: SessionCompletionState
    destination: ProgressDestination
    message: str
    allocated_buffer_minutes: int = 0
    carryover_count: int = 0

class TaskMemoryBacklogItem(BaseModel):
    id: str
    task_id: str
    title: str
    category: str
    priority: str
    remaining_effort: int
    origin_week: str
    carryover_count: int
    postponement_count: int
    last_postponed_reason: Optional[str] = None
    eligible_for_sunday: bool = True
    deadline: Optional[datetime] = None
    model_config = {"from_attributes": True}

class SundayRecoveryPlanResponse(BaseModel):
    sunday_date: date
    net_usable_capacity_minutes: int
    scheduled_backlog_items: List[TaskMemoryBacklogItem]
    overflow_backlog_items: List[TaskMemoryBacklogItem]
    policy_enforced: str = "SUNDAY_BACKLOG_RECOVERY_ONLY"
    message: str
