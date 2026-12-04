from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.routine import RoutineExtractionResponse
from app.schemas.task import (
    CognitiveLoad,
    PreferredWindow,
    SubtaskItem,
    TaskCategory,
    TaskPriority,
)


class AIConfigStatusResponse(BaseModel):
    provider: str = "groq"
    configured: bool
    key_source: Literal["user", "server", "none"] = "none"
    has_custom_groq_key: bool = False
    key_preview: Optional[str] = None
    primary_model: str
    fast_model: str
    stt_model: str
    timeout_seconds: float


class GroqApiKeySaveRequest(BaseModel):
    api_key: str = Field(..., min_length=10, max_length=256)
    verify: bool = Field(
        default=True,
        description="Verify key live against Groq before saving.",
    )


class GroqApiKeyStatusResponse(BaseModel):
    saved: bool
    verified: bool
    key_source: Literal["user", "server", "none"]
    has_custom_groq_key: bool
    groq_api_key_masked: Optional[str] = None
    model_tested: Optional[str] = None
    latency_ms: Optional[float] = None
    message: str


class GroqConnectionTestRequest(BaseModel):
    target: Literal["fast", "primary"] = Field(
        default="fast",
        description="Which configured model tier to test ('fast' or 'primary').",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="Optional Groq API key to test before saving.",
    )


class GroqConnectionTestResponse(BaseModel):
    connected: bool
    provider: str
    target: Literal["fast", "primary"]
    key_source: Literal["user", "server", "none"] = "server"
    model: str
    reply: str
    latency_ms: float
    usage: Dict[str, int] = Field(default_factory=dict)


class RoutingRuleItem(BaseModel):
    operation: str
    tier: Literal["fast", "primary", "stt"]
    model: str
    reasoning_effort: Optional[str] = None
    critical: bool
    allow_fallback: bool
    supports_structured_outputs: bool
    supports_tools: bool


class RoutingTableResponse(BaseModel):
    provider: str = "groq"
    rules: List[RoutingRuleItem]


# --- Stage 3: Structured Extraction & Classification Schemas ---


class TaskUnderstandRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000)
    reference_datetime: Optional[datetime] = None
    timezone: str = Field(default="UTC", max_length=64)


class TaskUnderstandLLMOutput(BaseModel):
    """Strict schema validated directly from Groq structured output."""

    task_name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    duration_minutes: Optional[int] = Field(default=None, ge=5, le=1440)
    deadline: Optional[str] = Field(
        default=None,
        description="ISO-8601 datetime string (YYYY-MM-DDTHH:MM:SS) or null if unspecified",
    )
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    cognitive_load: Literal["restorative", "light", "medium", "high"] = "medium"
    category: Literal["work", "study", "health", "personal", "chore", "creative"] = "work"
    preferred_window: Literal["morning", "afternoon", "evening", "any"] = "any"
    flexibility: Literal["fixed", "flexible"] = "flexible"
    splittable: bool = True
    minimum_session_minutes: Optional[int] = Field(default=None, ge=10, le=240)
    requires_confirmation: bool = False
    unknown_fields: List[str] = Field(default_factory=list)
    clarification_questions: List[str] = Field(default_factory=list)


class TaskUnderstandResponse(BaseModel):
    task_name: str
    description: Optional[str] = None
    duration_minutes: Optional[int] = None
    deadline: Optional[datetime] = None
    priority: Literal["low", "medium", "high", "critical"]
    mapped_priority: TaskPriority
    cognitive_load: Literal["restorative", "light", "medium", "high"]
    mapped_cognitive_load: CognitiveLoad
    category: TaskCategory
    preferred_window: PreferredWindow
    flexibility: Literal["fixed", "flexible"]
    splittable: bool
    minimum_session_minutes: Optional[int] = None
    requires_confirmation: bool
    unknown_fields: List[str] = Field(default_factory=list)
    clarification_questions: List[str] = Field(default_factory=list)
    original_instruction: str
    model_used: str


class TaskClassifyRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    estimated_duration: Optional[int] = Field(default=None, gt=0, le=1440)


class TaskClassifyLLMOutput(BaseModel):
    category: Literal["work", "study", "health", "personal", "chore", "creative"]
    difficulty: Literal["trivial", "easy", "moderate", "hard", "expert"]
    cognitive_load: Literal["restorative", "light", "medium", "deep_work"]
    recommended_priority: Literal["P1", "P2", "P3", "P4"]
    splittable_recommended: bool
    minimum_session_minutes: int = Field(..., ge=15, le=240)
    rationale: str = Field(..., min_length=3, max_length=500)


class TaskClassifyResponse(BaseModel):
    category: TaskCategory
    difficulty: Literal["trivial", "easy", "moderate", "hard", "expert"]
    cognitive_load: CognitiveLoad
    recommended_priority: TaskPriority
    splittable_recommended: bool
    minimum_session_minutes: int
    rationale: str
    model_used: str


class RoutineParseRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=4000)
    timezone: str = Field(default="UTC", max_length=64)


class AIRoutineExtractionResponse(RoutineExtractionResponse):
    model_used: str


class TaskBreakdownRequest(BaseModel):
    task_id: Optional[str] = None
    title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    estimated_duration: Optional[int] = Field(default=None, gt=0, le=1440)


class SubtaskLLMOutput(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    duration_minutes: int = Field(..., ge=10, le=240)
    cognitive_load: Literal["restorative", "light", "medium", "deep_work"]
    preferred_window: Literal["morning", "afternoon", "evening", "any"]
    prerequisite_index: Optional[int] = Field(default=None, ge=0)


class TaskBreakdownLLMOutput(BaseModel):
    suggested_subtasks: List[SubtaskLLMOutput] = Field(..., min_length=1, max_length=8)
    reasoning: str = Field(..., min_length=5, max_length=600)


class TaskBreakdownSuggestionResponse(BaseModel):
    parent_task_id: Optional[str] = None
    parent_title: str
    total_duration_minutes: int
    suggested_subtasks: List[SubtaskItem]
    reasoning: str
    requires_user_approval: bool = True
    model_used: str


# --- Stage 4: Agentic Function Calling & Tool Registry Schemas ---


class AgentToolInfo(BaseModel):
    name: str
    description: str
    permission_category: Literal["read", "write", "approval_required"]


class AgentToolsResponse(BaseModel):
    count: int
    tools: List[AgentToolInfo]


class AgentChatRequest(BaseModel):
    instruction: str = Field(..., min_length=2, max_length=2000)
    max_iterations: int = Field(default=5, ge=1, le=8)
    allow_write: bool = True
    context: Optional[Dict[str, str]] = None


class AgentToolTraceItem(BaseModel):
    step: int
    tool_name: str
    status: Literal["executed", "rejected", "duplicate_prevented", "failed"]
    requires_approval: bool = False
    duplicate_prevented: bool = False
    summary: str


from app.schemas.agent import InterruptionProposalResponse
from app.schemas.schedule import ScheduleProposalResponse


class AgentChatResponse(BaseModel):
    reply: str
    termination_reason: Literal["completed", "approval_required", "max_iterations_reached"]
    iterations_used: int
    max_iterations: int
    models_used: List[str]
    pending_approval_action_id: Optional[str] = None
    tool_trace: List[AgentToolTraceItem] = Field(default_factory=list)


# --- Stage 5: AI + OR-Tools Scheduling & Rescheduling Schemas ---


class InterruptionLLMOutput(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    duration_minutes: Optional[int] = Field(default=None, ge=10, le=720)
    start_time_hhmm: Optional[str] = Field(
        default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$"
    )
    deadline_hhmm: Optional[str] = Field(
        default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$"
    )
    is_fixed_appointment: bool = False
    priority: Literal["P1", "P2", "P3"] = "P1"
    urgency_reason: str = Field(..., min_length=3, max_length=300)
    requires_clarification: bool = False
    clarification_question: Optional[str] = None


class ConflictAnalysisLLMOutput(BaseModel):
    conflict_explanation: str = Field(..., min_length=5, max_length=600)
    resolution_options: List[str] = Field(..., min_length=1, max_length=5)


class AIHandleInterruptionRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=1500)
    target_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD")
    idempotency_key: Optional[str] = None


class AIHandleInterruptionResponse(BaseModel):
    interpretation: InterruptionLLMOutput
    proposal: InterruptionProposalResponse
    model_used: str


class AIRescheduleProposalRequest(BaseModel):
    instruction: Optional[str] = Field(default=None, max_length=1500)
    start_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD")
    end_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD")
    apply_minimum_disruption: bool = True


class AIRescheduleProposalResponse(BaseModel):
    extracted_task: Optional[TaskUnderstandResponse] = None
    created_task_id: Optional[str] = None
    schedule_proposal: ScheduleProposalResponse
    conflict_analysis: Optional[ConflictAnalysisLLMOutput] = None
    models_used: List[str] = Field(default_factory=list)


# --- Stage 6: Voice Intelligence Schemas ---


class VoiceTranscribeResponse(BaseModel):
    transcript: str
    english_transcript: Optional[str] = None
    detected_language: Optional[str] = None
    duration_seconds: Optional[float] = None
    stt_model_used: str
    action: Literal["transcribe_only", "understand_task", "handle_interruption", "agent"]
    latency_ms: float
    task_understanding: Optional[TaskUnderstandResponse] = None
    interruption_proposal: Optional[AIHandleInterruptionResponse] = None
    agent_result: Optional[AgentChatResponse] = None


# --- Stage 8: Reliability & Usage Schemas ---


class AIUsageResponse(BaseModel):
    date_utc: str
    user_requests_used: int
    user_daily_request_limit: int
    user_requests_remaining: int
    org_requests_today: int
    org_tokens_used: int
    org_daily_token_limit: int
    org_tokens_remaining: int
    rate_limit_hits: int
    provider_errors: int


class TaskSlotSuggestRequest(BaseModel):
    task_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional specific task IDs to place; defaults to active unscheduled tasks.",
    )
    target_date: Optional[str] = Field(
        default=None,
        description="Target YYYY-MM-DD date in user's local calendar (defaults to today).",
    )
    current_time_hhmm: Optional[str] = Field(
        default=None,
        description="Optional current wall-clock HH:MM so past hours today are avoided.",
    )
    include_ai_reasoning: bool = Field(
        default=False,
        description="Whether to run an extra LLM pass to embellish friendly reasoning text.",
    )


class SuggestedTaskSlot(BaseModel):
    task_id: str
    task_title: str
    priority: str
    duration_minutes: int
    target_date: str
    start_time_hhmm: str
    end_time_hhmm: str
    start_time_12h: str
    end_time_12h: str
    start_at_iso: str
    end_at_iso: str
    fits_today: bool = True
    suggestion_text: str
    reason: str


class TaskSlotSuggestResponse(BaseModel):
    target_date: str
    suggestions: List[SuggestedTaskSlot] = Field(default_factory=list)
    unplaced_tasks: List[Dict[str, Any]] = Field(default_factory=list)
    ai_summary: str
    model_used: str


class SmartTaskParseRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=4000)
    target_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD")
    timezone: str = Field(default="Asia/Kolkata", max_length=64)
    manual_priority: Optional[TaskPriority] = None
    manual_duration_minutes: Optional[int] = Field(default=None, ge=1, le=1440)
    auto_create: bool = True
    auto_schedule_explicit: bool = False


class SmartParsedTaskItem(BaseModel):
    task_id: Optional[str] = None
    title: str
    category: TaskCategory = TaskCategory.WORK
    priority: TaskPriority = TaskPriority.P3
    cognitive_load: CognitiveLoad = CognitiveLoad.MEDIUM
    duration_minutes: int = Field(..., ge=1, le=1440)
    preferred_window: PreferredWindow = PreferredWindow.ANY
    explicit_start_hhmm: Optional[str] = None
    explicit_end_hhmm: Optional[str] = None
    explicit_time_12h: Optional[str] = None
    time_mode: str = "duration_only"
    window_time_12h: Optional[str] = None
    scheduled_today: bool = False


class SmartTaskParseResponse(BaseModel):
    items: List[SmartParsedTaskItem] = Field(default_factory=list)
    created_count: int = 0
    scheduled_count: int = 0
    summary: str
    model_used: str
