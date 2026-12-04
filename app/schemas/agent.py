from enum import Enum
from datetime import datetime, date
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
from app.schemas.schedule import ScheduleBlockSchema

class PermissionTier(str, Enum):
    PRE_APPROVED = "PRE_APPROVED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    RESTRICTED = "RESTRICTED"

class ActionExecutionStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    ROLLED_BACK = "rolled_back"

class InterruptionIntakeRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Voice transcript or text interruption")
    idempotency_key: Optional[str] = None
    target_date: Optional[date] = None

class ScheduleDiffItem(BaseModel):
    item_id: str
    title: str
    change_type: str  # "ADDED", "MOVED", "UNCHANGED", "DEFERRED", "REMOVED"
    before_start_at: Optional[datetime] = None
    before_end_at: Optional[datetime] = None
    after_start_at: Optional[datetime] = None
    after_end_at: Optional[datetime] = None
    movement_minutes: int = 0
    reason: Optional[str] = None

class SideBySideScheduleDiff(BaseModel):
    current_version: int
    proposed_version: int
    disruption_score: int
    moved_count: int
    added_count: int
    deferred_count: int
    diff_items: List[ScheduleDiffItem]
    before_blocks: List[ScheduleBlockSchema]
    after_blocks: List[ScheduleBlockSchema]
    is_feasible: bool = True
    conflict_explanation: Optional[str] = None
    resolution_options: List[str] = Field(default_factory=list)

class InterruptionProposalResponse(BaseModel):
    action_id: str
    idempotency_key: str
    extracted_summary: str
    permission_tier: PermissionTier
    status: ActionExecutionStatus
    requires_explicit_approval: bool
    diff: SideBySideScheduleDiff
    audit_message: str

class ActionApprovalRequest(BaseModel):
    idempotency_key: str = Field(..., description="Idempotency key to prevent duplicate execution on retry")

class ActionApprovalResponse(BaseModel):
    action_id: str
    status: ActionExecutionStatus
    active_schedule_version: int
    applied_at: datetime
    message: str
    undo_available: bool = True

class ActionRollbackResponse(BaseModel):
    action_id: str
    status: ActionExecutionStatus
    reverted_to_schedule_version: int
    message: str

class AgentActionAuditItem(BaseModel):
    id: str
    user_id: str
    idempotency_key: str
    tool_called: str
    permission_tier: str
    execution_status: str
    created_at: datetime
    proposed_payload: Dict[str, Any]
    model_config = ConfigDict(from_attributes=True)
