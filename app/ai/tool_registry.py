from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.ai.groq_service import sanitize_sensitive_text
from app.ai.task_classifier import task_classifier_service
from app.models.agent_action import AgentAction
from app.models.commitment import Commitment
from app.models.routine import RoutineItem
from app.models.schedule import Schedule
from app.models.task import Task
from app.models.task_backlog import TaskBacklog
from app.models.user import User
from app.schemas.lifecycle import SessionCompletionState, TaskProgressUpdateRequest
from app.schemas.task import CognitiveLoad, PreferredWindow, TaskCategory, TaskPriority
from app.services.adaptation_service import adaptation_service
from app.services.availability_service import availability_engine
from app.services.lifecycle_service import lifecycle_service
from app.services.optimizer_service import scheduling_optimizer


class ToolValidationError(Exception):
    """Raised when tool arguments fail Pydantic validation."""


class ToolPermissionError(Exception):
    """Raised when an operation is unauthorized or requires explicit user approval."""


ToolPermissionCategory = Literal["read", "write", "approval_required"]


@dataclass
class ToolDefinition:
    name: str
    description: str
    permission_category: ToolPermissionCategory
    args_schema: Type[BaseModel]
    handler: Callable[[AsyncSession, User, BaseModel], Awaitable[Dict[str, Any]]]

    def to_groq_tool_param(self) -> Dict[str, Any]:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


# --- Tool Argument Pydantic Schemas ---


class EmptyToolArgs(BaseModel):
    pass


class GetRoutineArgs(BaseModel):
    day_of_week: Optional[int] = Field(
        default=None,
        ge=0,
        le=6,
        description="Optional day filter (0=Sunday .. 6=Saturday). Null returns all days.",
    )


def _parse_flexible_date(val: Any) -> Optional[date]:
    if val is None or val == "":
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, str):
        s = val.strip()
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
            except ValueError:
                raise ValueError("Expected date in YYYY-MM-DD format")
    raise ValueError("Expected date in YYYY-MM-DD format")


def _parse_flexible_datetime(val: Any) -> Optional[datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, str):
        s = val.strip()
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            try:
                d = date.fromisoformat(s[:10])
                return datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc)
            except ValueError:
                raise ValueError("Expected ISO-8601 datetime string")
    raise ValueError("Expected ISO-8601 datetime string")


class DateRangeArgs(BaseModel):
    start_date: Optional[str] = Field(default=None, description="Start date (YYYY-MM-DD). Defaults to today.")
    end_date: Optional[str] = Field(default=None, description="End date (YYYY-MM-DD). Defaults to start_date.")

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _validate_date_str(cls, v: Any) -> Optional[str]:
        parsed = _parse_flexible_date(v)
        return parsed.isoformat() if parsed else None

    def parsed_start(self) -> Optional[date]:
        return _parse_flexible_date(self.start_date)

    def parsed_end(self) -> Optional[date]:
        return _parse_flexible_date(self.end_date)


class CreateTaskArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=1500)
    category: TaskCategory = TaskCategory.WORK
    priority: TaskPriority = TaskPriority.P3
    cognitive_load: CognitiveLoad = CognitiveLoad.MEDIUM
    estimated_duration: int = Field(..., ge=10, le=1440)
    deadline: Optional[str] = Field(default=None, description="Optional ISO-8601 deadline string.")
    splittable: bool = True
    min_session_duration: int = Field(default=30, ge=15, le=240)
    preferred_window: PreferredWindow = PreferredWindow.ANY

    @field_validator("deadline", mode="before")
    @classmethod
    def _validate_deadline(cls, v: Any) -> Optional[str]:
        parsed = _parse_flexible_datetime(v)
        return parsed.isoformat() if parsed else None

    def parsed_deadline(self) -> Optional[datetime]:
        return _parse_flexible_datetime(self.deadline)


class UpdateTaskArgs(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=64)
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=1500)
    priority: Optional[TaskPriority] = None
    category: Optional[TaskCategory] = None
    cognitive_load: Optional[CognitiveLoad] = None
    estimated_duration: Optional[int] = Field(default=None, ge=10, le=1440)
    remaining_effort: Optional[int] = Field(default=None, ge=0, le=1440)
    deadline: Optional[str] = Field(default=None, description="Optional ISO-8601 deadline string.")
    preferred_window: Optional[PreferredWindow] = None

    @field_validator("deadline", mode="before")
    @classmethod
    def _validate_deadline(cls, v: Any) -> Optional[str]:
        parsed = _parse_flexible_datetime(v)
        return parsed.isoformat() if parsed else None

    def parsed_deadline(self) -> Optional[datetime]:
        return _parse_flexible_datetime(self.deadline)


class ClassifyTaskToolArgs(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    description: Optional[str] = Field(default=None, max_length=1500)
    estimated_duration: Optional[int] = Field(default=None, gt=0, le=1440)


class RetrieveTaskMemoryArgs(BaseModel):
    include_archived: bool = False
    limit: int = Field(default=15, ge=1, le=50)


class GenerateScheduleArgs(BaseModel):
    start_date: Optional[str] = Field(default=None, description="Start date (YYYY-MM-DD).")
    end_date: Optional[str] = Field(default=None, description="End date (YYYY-MM-DD).")
    apply_minimum_disruption: bool = False

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _validate_date_str(cls, v: Any) -> Optional[str]:
        parsed = _parse_flexible_date(v)
        return parsed.isoformat() if parsed else None


class RequestRescheduleArgs(BaseModel):
    interruption_text: str = Field(..., min_length=3, max_length=1000)
    target_date: Optional[str] = Field(default=None, description="Optional target date (YYYY-MM-DD).")

    @field_validator("target_date", mode="before")
    @classmethod
    def _validate_date_str(cls, v: Any) -> Optional[str]:
        parsed = _parse_flexible_date(v)
        return parsed.isoformat() if parsed else None


class MoveTaskToBufferArgs(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=64)
    remaining_duration_minutes: Optional[int] = Field(default=None, ge=10, le=1440)
    reason: Optional[str] = Field(default=None, max_length=500)


class RequestUserApprovalArgs(BaseModel):
    action_summary: str = Field(..., min_length=5, max_length=400)
    operation_type: str = Field(..., min_length=2, max_length=64)
    proposed_details: Dict[str, Any] = Field(default_factory=dict)


# --- Tool Handlers (Strictly User-Scoped & Validated) ---


async def _handle_get_user_routine(db: AsyncSession, user: User, args: GetRoutineArgs) -> Dict[str, Any]:
    stmt = select(RoutineItem).where(RoutineItem.user_id == user.id)
    if args.day_of_week is not None:
        stmt = stmt.where((RoutineItem.day_of_week == args.day_of_week) | (RoutineItem.day_of_week.is_(None)))
    stmt = stmt.order_by(RoutineItem.start_time)
    res = await db.execute(stmt)
    items = res.scalars().all()
    return {
        "count": len(items),
        "routines": [
            {
                "id": item.id,
                "name": item.name,
                "day_of_week": item.day_of_week,
                "start_time": item.start_time,
                "end_time": item.end_time,
                "flexibility": item.flexibility,
                "is_protected": item.is_protected,
            }
            for item in items
        ],
    }


async def _handle_get_user_commitments(db: AsyncSession, user: User, args: DateRangeArgs) -> Dict[str, Any]:
    stmt = select(Commitment).where(Commitment.user_id == user.id)
    start_d = args.parsed_start()
    end_d = args.parsed_end()
    if start_d is not None:
        start_dt = datetime.combine(start_d, datetime.min.time(), tzinfo=timezone.utc)
        stmt = stmt.where(Commitment.end_at >= start_dt)
    if end_d is not None:
        end_dt = datetime.combine(end_d, datetime.max.time(), tzinfo=timezone.utc)
        stmt = stmt.where(Commitment.start_at <= end_dt)
    stmt = stmt.order_by(Commitment.start_at)
    res = await db.execute(stmt)
    items = res.scalars().all()
    return {
        "count": len(items),
        "commitments": [
            {
                "id": c.id,
                "title": c.title,
                "start_at": c.start_at.isoformat(),
                "end_at": c.end_at.isoformat(),
                "commitment_type": c.commitment_type,
                "source": c.source,
            }
            for c in items
        ],
    }


async def _handle_get_available_time(db: AsyncSession, user: User, args: DateRangeArgs) -> Dict[str, Any]:
    start_d = args.parsed_start() or date.today()
    end_d = args.parsed_end() or start_d
    if end_d < start_d:
        raise ToolValidationError("end_date cannot be earlier than start_date.")
    if (end_d - start_d).days > 14:
        end_d = start_d + timedelta(days=14)
    avail = await availability_engine.calculate_range_availability(
        db=db, user=user, start_date=start_d, end_date=end_d
    )
    return {
        "start_date": avail.start_date.isoformat(),
        "end_date": avail.end_date.isoformat(),
        "total_raw_free_minutes": avail.total_raw_free_minutes,
        "total_reserved_buffer_minutes": avail.total_reserved_buffer_minutes,
        "total_usable_work_minutes": avail.total_usable_work_minutes,
        "days": [
            {
                "date": d.target_date.isoformat(),
                "raw_free_minutes": d.raw_free_minutes,
                "usable_work_minutes": d.usable_work_minutes,
                "free_intervals": [
                    {
                        "start": iv.start_at.isoformat(),
                        "end": iv.end_at.isoformat(),
                        "minutes": iv.duration_minutes,
                        "is_usable_work": iv.is_usable_work,
                    }
                    for iv in d.free_intervals
                ],
            }
            for d in avail.days
        ],
    }


async def _handle_get_current_schedule(db: AsyncSession, user: User, _: EmptyToolArgs) -> Dict[str, Any]:
    priority_order = case((Schedule.status == "confirmed", 0), else_=1)
    stmt = (
        select(Schedule)
        .options(selectinload(Schedule.blocks))
        .where(Schedule.user_id == user.id, Schedule.status.in_(["confirmed", "proposed"]))
        .order_by(priority_order, Schedule.created_at.desc())
        .limit(1)
    )
    res = await db.execute(stmt)
    sched = res.scalar_one_or_none()
    if not sched:
        return {"has_schedule": False, "blocks": []}
    return {
        "has_schedule": True,
        "schedule_id": sched.id,
        "version_number": sched.version_number,
        "status": sched.status,
        "start_date": sched.start_date.isoformat(),
        "end_date": sched.end_date.isoformat(),
        "blocks": [
            {
                "id": b.id,
                "block_type": b.block_type,
                "title": b.title,
                "start_at": b.start_at.isoformat(),
                "end_at": b.end_at.isoformat(),
                "is_locked": b.is_locked,
            }
            for b in sorted(sched.blocks, key=lambda x: x.start_at)[:30]
        ],
    }


async def _handle_create_task(db: AsyncSession, user: User, args: CreateTaskArgs) -> Dict[str, Any]:
    new_task = Task(
        user_id=user.id,
        title=args.title.strip(),
        description=args.description,
        category=args.category.value,
        priority=args.priority.value,
        cognitive_load=args.cognitive_load.value,
        estimated_duration=args.estimated_duration,
        remaining_effort=args.estimated_duration,
        deadline=args.parsed_deadline(),
        splittable=args.splittable,
        min_session_duration=args.min_session_duration,
        preferred_window=args.preferred_window.value,
        status="inbox",
    )
    db.add(new_task)
    await db.commit()
    await db.refresh(new_task)
    return {
        "created": True,
        "task_id": new_task.id,
        "title": new_task.title,
        "priority": new_task.priority,
        "estimated_duration": new_task.estimated_duration,
        "status": new_task.status,
    }


async def _handle_update_task(db: AsyncSession, user: User, args: UpdateTaskArgs) -> Dict[str, Any]:
    res = await db.execute(
        select(Task).where(Task.id == args.task_id, Task.user_id == user.id)
    )
    task = res.scalar_one_or_none()
    if not task:
        raise ToolPermissionError("Task not found or not owned by authenticated user.")

    updates = args.model_dump(exclude_unset=True, exclude={"task_id", "deadline"})
    for field, val in updates.items():
        if val is not None and hasattr(task, field):
            setattr(task, field, val.value if hasattr(val, "value") else val)
    if args.deadline is not None:
        task.deadline = args.parsed_deadline()

    await db.commit()
    await db.refresh(task)
    return {
        "updated": True,
        "task_id": task.id,
        "title": task.title,
        "priority": task.priority,
        "remaining_effort": task.remaining_effort,
        "status": task.status,
    }


async def _handle_classify_task(_db: AsyncSession, user: User, args: ClassifyTaskToolArgs) -> Dict[str, Any]:
    res = await task_classifier_service.classify_task(
        title=args.title,
        description=args.description,
        estimated_duration=args.estimated_duration,
        user_id=user.id,
    )
    return res.model_dump(mode="json")


async def _handle_retrieve_task_memory(db: AsyncSession, user: User, args: RetrieveTaskMemoryArgs) -> Dict[str, Any]:
    stmt = (
        select(TaskBacklog, Task)
        .join(Task, TaskBacklog.task_id == Task.id)
        .where(TaskBacklog.user_id == user.id)
    )
    if not args.include_archived:
        stmt = stmt.where(TaskBacklog.is_archived.is_(False))
    stmt = stmt.order_by(TaskBacklog.carryover_count.desc()).limit(args.limit)
    res = await db.execute(stmt)
    rows = res.all()
    return {
        "count": len(rows),
        "backlog_items": [
            {
                "backlog_id": bl.id,
                "task_id": t.id,
                "title": t.title,
                "priority": t.priority,
                "remaining_effort": t.remaining_effort,
                "carryover_count": bl.carryover_count,
                "eligible_for_sunday": bl.eligible_for_sunday,
            }
            for bl, t in rows
        ],
    }


async def _handle_calculate_remaining_capacity(db: AsyncSession, user: User, args: DateRangeArgs) -> Dict[str, Any]:
    start_d = args.parsed_start() or date.today()
    end_d = args.parsed_end() or start_d
    avail = await availability_engine.calculate_range_availability(
        db=db, user=user, start_date=start_d, end_date=end_d
    )
    tasks_res = await db.execute(
        select(Task).where(
            Task.user_id == user.id,
            Task.status.in_(["inbox", "scheduled", "partially_completed"]),
        )
    )
    pending_tasks = tasks_res.scalars().all()
    pending_minutes = sum(t.remaining_effort for t in pending_tasks)
    usable = avail.total_usable_work_minutes
    return {
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "usable_capacity_minutes": usable,
        "pending_workload_minutes": pending_minutes,
        "remaining_capacity_minutes": usable - pending_minutes,
        "overloaded": pending_minutes > usable,
    }


async def _handle_generate_schedule(db: AsyncSession, user: User, args: GenerateScheduleArgs) -> Dict[str, Any]:
    start_d = _parse_flexible_date(args.start_date) or date.today()
    end_d = _parse_flexible_date(args.end_date)
    proposal = await scheduling_optimizer.generate_schedule(
        db=db,
        user=user,
        start_date=start_d,
        end_date=end_d,
        apply_minimum_disruption=args.apply_minimum_disruption,
    )
    return {
        "schedule_id": proposal.schedule_id,
        "status": proposal.status,
        "version_number": proposal.version_number,
        "scheduled_blocks_count": proposal.scheduled_task_count,
        "unscheduled_count": proposal.unscheduled_task_count,
        "confidence_score": proposal.confidence_score,
        "validation_status": proposal.validation_status,
        "objective_diagnostics": proposal.objective_diagnostics,
        "requires_user_confirmation": True,
    }


async def _handle_request_reschedule(db: AsyncSession, user: User, args: RequestRescheduleArgs) -> Dict[str, Any]:
    target_d = _parse_flexible_date(args.target_date)
    proposal = await adaptation_service.propose_adaptation(
        db=db,
        user=user,
        interruption_text=args.interruption_text,
        target_date=target_d,
    )
    return {
        "action_id": proposal.action_id,
        "permission_tier": proposal.permission_tier.value,
        "status": proposal.status.value,
        "requires_user_approval": proposal.requires_explicit_approval,
        "summary": proposal.extracted_summary,
        "added_blocks": proposal.diff.added_count,
        "moved_blocks": proposal.diff.moved_count,
        "disruption_score": proposal.diff.disruption_score,
    }


async def _handle_move_task_to_buffer(db: AsyncSession, user: User, args: MoveTaskToBufferArgs) -> Dict[str, Any]:
    req = TaskProgressUpdateRequest(
        completion_state=SessionCompletionState.PARTIALLY_COMPLETED,
        remaining_duration_minutes=args.remaining_duration_minutes,
        session_notes=args.reason or "Moved to buffer via AI assistant",
    )
    try:
        res = await lifecycle_service.record_task_progress(
            db=db, user=user, task_id=args.task_id, request=req
        )
    except ValueError:
        raise ToolPermissionError("Task not found or not owned by authenticated user.")
    return res.model_dump(mode="json")


async def _handle_request_user_approval(db: AsyncSession, user: User, args: RequestUserApprovalArgs) -> Dict[str, Any]:
    action = AgentAction(
        user_id=user.id,
        idempotency_key=f"approval-{user.id[:8]}-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        tool_called="request_user_approval",
        permission_tier="APPROVAL_REQUIRED",
        execution_status="pending_approval",
    )
    action.proposed_payload = {
        "action_summary": args.action_summary,
        "operation_type": args.operation_type,
        "proposed_details": args.proposed_details,
    }
    db.add(action)
    await db.commit()
    await db.refresh(action)
    return {
        "approval_requested": True,
        "action_id": action.id,
        "status": "pending_approval",
        "action_summary": args.action_summary,
    }


class ToolRegistry:
    """
    Controlled backend registry of agent-callable tools.
    Enforces registration allowlist, Pydantic argument validation, permission checks,
    and user ownership scoping on every execution.
    """

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "permission_category": t.permission_category,
            }
            for t in self._tools.values()
        ]

    def to_groq_tools(self) -> List[Dict[str, Any]]:
        return [t.to_groq_tool_param() for t in self._tools.values()]

    def _register_default_tools(self) -> None:
        defaults = [
            ToolDefinition(
                name="get_user_routine",
                description="Retrieve the authenticated user's daily/weekly routine blocks.",
                permission_category="read",
                args_schema=GetRoutineArgs,
                handler=_handle_get_user_routine,
            ),
            ToolDefinition(
                name="get_user_commitments",
                description="Retrieve fixed and recurring calendar commitments for the user.",
                permission_category="read",
                args_schema=DateRangeArgs,
                handler=_handle_get_user_commitments,
            ),
            ToolDefinition(
                name="get_available_time",
                description="Calculate free-time intervals and usable capacity over a date range.",
                permission_category="read",
                args_schema=DateRangeArgs,
                handler=_handle_get_available_time,
            ),
            ToolDefinition(
                name="get_current_schedule",
                description="Retrieve the user's current confirmed or proposed schedule blocks.",
                permission_category="read",
                args_schema=EmptyToolArgs,
                handler=_handle_get_current_schedule,
            ),
            ToolDefinition(
                name="create_task",
                description="Create a validated task in the user's inbox.",
                permission_category="write",
                args_schema=CreateTaskArgs,
                handler=_handle_create_task,
            ),
            ToolDefinition(
                name="update_task",
                description="Update permitted fields on an existing task owned by the user.",
                permission_category="write",
                args_schema=UpdateTaskArgs,
                handler=_handle_update_task,
            ),
            ToolDefinition(
                name="classify_task",
                description="Classify a task's difficulty, category, and cognitive load.",
                permission_category="read",
                args_schema=ClassifyTaskToolArgs,
                handler=_handle_classify_task,
            ),
            ToolDefinition(
                name="retrieve_task_memory",
                description="Find unfinished, postponed, and deferred tasks in persistent Task Memory.",
                permission_category="read",
                args_schema=RetrieveTaskMemoryArgs,
                handler=_handle_retrieve_task_memory,
            ),
            ToolDefinition(
                name="calculate_remaining_capacity",
                description="Calculate net remaining workload capacity vs pending task effort.",
                permission_category="read",
                args_schema=DateRangeArgs,
                handler=_handle_calculate_remaining_capacity,
            ),
            ToolDefinition(
                name="generate_schedule",
                description="Run the deterministic scheduling optimizer to produce a proposed schedule.",
                permission_category="approval_required",
                args_schema=GenerateScheduleArgs,
                handler=_handle_generate_schedule,
            ),
            ToolDefinition(
                name="request_reschedule",
                description="Propose a minimum-disruption reschedule in response to an interruption.",
                permission_category="approval_required",
                args_schema=RequestRescheduleArgs,
                handler=_handle_request_reschedule,
            ),
            ToolDefinition(
                name="move_task_to_buffer",
                description="Move unfinished task effort into a daily buffer slot or Task Memory backlog.",
                permission_category="write",
                args_schema=MoveTaskToBufferArgs,
                handler=_handle_move_task_to_buffer,
            ),
            ToolDefinition(
                name="request_user_approval",
                description="Create a pending approval record asking the user before a protected action.",
                permission_category="approval_required",
                args_schema=RequestUserApprovalArgs,
                handler=_handle_request_user_approval,
            ),
        ]
        for tool in defaults:
            self.register(tool)

    async def execute_tool(
        self,
        db: AsyncSession,
        user: User,
        tool_name: str,
        raw_arguments: Any,
        allow_write: bool = True,
    ) -> Dict[str, Any]:
        tool = self.get(tool_name)
        if not tool:
            raise ToolPermissionError(f"Tool '{tool_name}' is not registered.")

        if tool.permission_category in {"write", "approval_required"} and not allow_write:
            raise ToolPermissionError(
                f"Tool '{tool_name}' requires user write/approval permission (disabled in read-only mode)."
            )

        if isinstance(raw_arguments, str):
            raw_str = raw_arguments.strip() or "{}"
            try:
                args_dict = json.loads(raw_str)
            except json.JSONDecodeError:
                raise ToolValidationError("Tool arguments must be valid JSON.")
        elif isinstance(raw_arguments, dict):
            args_dict = raw_arguments
        else:
            raise ToolValidationError("Tool arguments must be a JSON object.")

        if not isinstance(args_dict, dict):
            raise ToolValidationError("Tool arguments JSON must decode to an object.")

        try:
            validated_args = tool.args_schema.model_validate(args_dict)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {"msg": "Validation failed"}
            loc = ".".join(str(x) for x in first_err.get("loc", []))
            msg = sanitize_sensitive_text(str(first_err.get("msg", "Invalid argument")))
            raise ToolValidationError(f"Invalid argument '{loc}': {msg}")

        return await tool.handler(db, user, validated_args)


tool_registry = ToolRegistry()
