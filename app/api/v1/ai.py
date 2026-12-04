from datetime import date
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agent_orchestrator import agent_orchestrator
from app.ai.groq_service import (
    GroqConfigurationError,
    GroqProviderError,
    GroqService,
    groq_service,
    set_request_groq_api_key,
)
from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.reliability import ai_quota_tracker
from app.ai.task_classifier import task_classifier_service
from app.ai.task_understanding import task_understanding_service
from app.ai.tool_registry import tool_registry
from app.api.deps import get_current_user
from app.core.security import encrypt_secret, mask_api_key
from app.db.session import get_db
from app.models.task import Task
from app.models.user import User, UserPreference
from app.schemas.ai import (
    AgentChatRequest,
    AgentChatResponse,
    AgentToolInfo,
    AgentToolsResponse,
    AIConfigStatusResponse,
    AIHandleInterruptionRequest,
    AIHandleInterruptionResponse,
    AIRescheduleProposalRequest,
    AIRescheduleProposalResponse,
    AIRoutineExtractionResponse,
    AIUsageResponse,
    GroqApiKeySaveRequest,
    GroqApiKeyStatusResponse,
    GroqConnectionTestRequest,
    GroqConnectionTestResponse,
    RoutineParseRequest,
    RoutingRuleItem,
    RoutingTableResponse,
    SmartTaskParseRequest,
    SmartTaskParseResponse,
    TaskBreakdownRequest,
    TaskBreakdownSuggestionResponse,
    TaskClassifyRequest,
    TaskClassifyResponse,
    TaskSlotSuggestRequest,
    TaskSlotSuggestResponse,
    TaskUnderstandRequest,
    TaskUnderstandResponse,
)
from app.scheduling.rescheduler import ai_rescheduler_service
from app.scheduling.slot_suggester import task_slot_suggester

router = APIRouter()


def _raise_ai_http_error(exc: Exception) -> None:
    if isinstance(exc, GroqConfigurationError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    if isinstance(exc, GroqProviderError):
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers=headers,
        )
    raise exc


@router.get(
    "/status",
    response_model=AIConfigStatusResponse,
    summary="Check non-sensitive Groq AI configuration status for current user",
)
async def get_ai_status(current_user: User = Depends(get_current_user)):
    return AIConfigStatusResponse(**groq_service.get_status(user_id=current_user.id))


@router.put(
    "/groq-key",
    response_model=GroqApiKeyStatusResponse,
    summary="Verify and store the current user's personal Groq API key (encrypted at rest)",
)
async def save_user_groq_key(
    request: GroqApiKeySaveRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    cleaned_key = (request.api_key or "").strip()
    if not GroqService._is_valid_key_string(cleaned_key) or not cleaned_key.startswith("gsk_"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please enter a valid Groq API key starting with 'gsk_'.",
        )

    tested_model: str | None = None
    latency_ms: float | None = None
    if request.verify:
        temp_service = GroqService(api_key=cleaned_key)
        temp_router = ModelRouter(service=temp_service)
        try:
            routed = await temp_router.execute_chat(
                operation=AIOperation.CONNECTIVITY_CHECK_FAST,
                messages=[
                    {"role": "system", "content": "Respond briefly to confirm connectivity."},
                    {"role": "user", "content": "Reply with the exact word: OK"},
                ],
                temperature=0.0,
                max_completion_tokens=64,
                user_id=current_user.id,
            )
            tested_model = routed.executed_model
            latency_ms = routed.latency_ms
        except GroqProviderError as exc:
            if exc.error_code in ("auth_error", "permission_denied"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid Groq API key. Please double-check your key from console.groq.com.",
                )
            raise HTTPException(
                status_code=exc.status_code,
                detail=exc.message,
            )

    result = await db.execute(
        select(UserPreference).where(UserPreference.user_id == current_user.id)
    )
    pref = result.scalar_one_or_none()
    if not pref:
        pref = UserPreference(user_id=current_user.id)
        db.add(pref)

    pref.groq_api_key_encrypted = encrypt_secret(cleaned_key)
    await db.commit()
    await db.refresh(pref)

    groq_service.set_user_api_key(current_user.id, cleaned_key)
    set_request_groq_api_key(cleaned_key)

    return GroqApiKeyStatusResponse(
        saved=True,
        verified=bool(request.verify),
        key_source="user",
        has_custom_groq_key=True,
        groq_api_key_masked=mask_api_key(cleaned_key),
        model_tested=tested_model,
        latency_ms=latency_ms,
        message=(
            f"Groq API key verified ({round(latency_ms or 0)} ms) and saved. All AI features now use your Groq account."
            if request.verify
            else "Groq API key saved. All AI features now use your Groq account."
        ),
    )


@router.delete(
    "/groq-key",
    response_model=GroqApiKeyStatusResponse,
    summary="Remove the current user's custom Groq API key",
)
async def delete_user_groq_key(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(UserPreference).where(UserPreference.user_id == current_user.id)
    )
    pref = result.scalar_one_or_none()
    if pref:
        pref.groq_api_key_encrypted = None
        await db.commit()

    groq_service.clear_user_api_key(current_user.id)
    set_request_groq_api_key(None)
    after_status = groq_service.get_status(user_id=current_user.id)

    return GroqApiKeyStatusResponse(
        saved=False,
        verified=False,
        key_source=after_status["key_source"],
        has_custom_groq_key=False,
        groq_api_key_masked=None,
        message=(
            "Personal Groq key removed. App reverted to server default key."
            if after_status["configured"]
            else "Personal Groq key removed. Add a Groq API key to re-enable AI features."
        ),
    )


@router.get(
    "/usage",
    response_model=AIUsageResponse,
    summary="Inspect current daily org and per-user AI quota and error counters",
)
async def get_ai_usage(current_user: User = Depends(get_current_user)):
    return AIUsageResponse(**ai_quota_tracker.get_usage_summary(user_id=current_user.id))


@router.get(
    "/routing-table",
    response_model=RoutingTableResponse,
    summary="Inspect centralized operation-to-model routing rules",
)
async def get_routing_table(current_user: User = Depends(get_current_user)):
    rows = [RoutingRuleItem(**row) for row in model_router.get_routing_table()]
    return RoutingTableResponse(provider="groq", rules=rows)


@router.post(
    "/test-connection",
    response_model=GroqConnectionTestResponse,
    summary="Run a live connectivity check via the centralized ModelRouter",
)
async def test_groq_connection(
    request: GroqConnectionTestRequest = GroqConnectionTestRequest(),
    current_user: User = Depends(get_current_user),
):
    operation = (
        AIOperation.CONNECTIVITY_CHECK_PRIMARY
        if request.target == "primary"
        else AIOperation.CONNECTIVITY_CHECK_FAST
    )
    candidate_key = (request.api_key or "").strip() or None
    router_to_use = (
        ModelRouter(service=GroqService(api_key=candidate_key))
        if candidate_key
        else model_router
    )
    key_source = "user" if candidate_key else groq_service.get_status(user_id=current_user.id)["key_source"]
    try:
        routed = await router_to_use.execute_chat(
            operation=operation,
            messages=[
                {
                    "role": "system",
                    "content": "Respond briefly to confirm connectivity.",
                },
                {
                    "role": "user",
                    "content": "Reply with the exact word: OK",
                },
            ],
            temperature=0.0,
            max_completion_tokens=128,
            user_id=current_user.id,
        )
        if not routed.content:
            raise GroqProviderError(
                status_code=502,
                message="AI provider returned an empty response.",
            )
        return GroqConnectionTestResponse(
            connected=True,
            provider="groq",
            target=request.target,
            key_source=key_source,
            model=routed.executed_model,
            reply=routed.content,
            latency_ms=routed.latency_ms,
            usage=routed.usage,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/understand-input",
    response_model=TaskUnderstandResponse,
    summary="Extract structured task attributes from natural-language text or voice transcripts",
)
async def understand_task_input(
    request: TaskUnderstandRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        tz = request.timezone or current_user.timezone or "UTC"
        return await task_understanding_service.understand_task(
            text=request.text,
            reference_datetime=request.reference_datetime,
            timezone_name=tz,
            user_id=current_user.id,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/parse-routine",
    response_model=AIRoutineExtractionResponse,
    summary="Parse recurring daily/weekly routine commitments via Groq structured extraction",
)
async def parse_routine_input(
    request: RoutineParseRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        tz = request.timezone or current_user.timezone or "UTC"
        return await task_understanding_service.parse_routine(
            text=request.text,
            timezone_name=tz,
            user_id=current_user.id,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/classify-task",
    response_model=TaskClassifyResponse,
    summary="Classify task category, difficulty, and cognitive load",
)
async def classify_task_input(
    request: TaskClassifyRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        return await task_classifier_service.classify_task(
            title=request.title,
            description=request.description,
            estimated_duration=request.estimated_duration,
            user_id=current_user.id,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/breakdown-task",
    response_model=TaskBreakdownSuggestionResponse,
    summary="Generate intelligent subtask breakdown using the primary reasoning model",
)
async def breakdown_task_input(
    request: TaskBreakdownRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    title = request.title
    description = request.description
    duration = request.estimated_duration
    parent_task_id = request.task_id

    if parent_task_id is not None:
        result = await db.execute(
            select(Task).where(Task.id == parent_task_id, Task.user_id == current_user.id)
        )
        task = result.scalar_one_or_none()
        if not task:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Task not found or not accessible",
            )
        title = title or task.title
        description = description or task.description
        duration = duration or task.estimated_duration

    if not title or not duration:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Both title and estimated_duration (or a valid task_id) are required.",
        )

    try:
        return await task_understanding_service.breakdown_task(
            title=title,
            estimated_duration=duration,
            description=description,
            parent_task_id=parent_task_id,
            user_id=current_user.id,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.get(
    "/tools",
    response_model=AgentToolsResponse,
    summary="List registered backend tools exposed to the AI agent orchestrator",
)
async def list_agent_tools(current_user: User = Depends(get_current_user)):
    items = [AgentToolInfo(**t) for t in tool_registry.list_tools()]
    return AgentToolsResponse(count=len(items), tools=items)


@router.post(
    "/agent",
    response_model=AgentChatResponse,
    summary="Execute a controlled, tool-enabled agentic workflow using Groq function calling",
)
async def run_agent_orchestrator(
    request: AgentChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        res = await agent_orchestrator.run(
            db=db,
            user=current_user,
            instruction=request.instruction,
            max_iterations=request.max_iterations,
            allow_write=request.allow_write,
            context=request.context,
        )
        return AgentChatResponse(**res)
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/handle-interruption",
    response_model=AIHandleInterruptionResponse,
    summary="Interpret urgent interruption via Groq primary model and generate validated schedule diff",
)
async def handle_interruption_ai(
    request: AIHandleInterruptionRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    parsed_target: date | None = None
    if request.target_date:
        try:
            parsed_target = date.fromisoformat(request.target_date)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="target_date must be YYYY-MM-DD",
            )
    try:
        return await ai_rescheduler_service.handle_interruption(
            db=db,
            user=current_user,
            text=request.text,
            target_date=parsed_target,
            idempotency_key=request.idempotency_key,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/generate-reschedule-proposal",
    response_model=AIRescheduleProposalResponse,
    summary="Convert natural-language instruction into validated OR-Tools CP-SAT schedule proposal",
)
async def generate_reschedule_proposal_ai(
    request: AIRescheduleProposalRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    parsed_start: date | None = None
    parsed_end: date | None = None
    try:
        if request.start_date:
            parsed_start = date.fromisoformat(request.start_date)
        if request.end_date:
            parsed_end = date.fromisoformat(request.end_date)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date and end_date must be YYYY-MM-DD",
        )
    try:
        return await ai_rescheduler_service.generate_reschedule_proposal(
            db=db,
            user=current_user,
            instruction=request.instruction,
            start_date=parsed_start,
            end_date=parsed_end,
            apply_minimum_disruption=request.apply_minimum_disruption,
        )
    except (GroqConfigurationError, GroqProviderError) as exc:
        _raise_ai_http_error(exc)


@router.post(
    "/suggest-task-slots",
    response_model=TaskSlotSuggestResponse,
    summary="Suggest optimal 12-hour time windows for one or multiple tasks around daily routines",
)
async def suggest_task_slots(
    request: TaskSlotSuggestRequest = TaskSlotSuggestRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    parsed_date: date | None = None
    if request.target_date:
        try:
            parsed_date = date.fromisoformat(request.target_date)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="target_date must be YYYY-MM-DD",
            )
    return await task_slot_suggester.suggest_slots(
        db=db,
        user=current_user,
        task_ids=request.task_ids,
        target_date=parsed_date,
        current_time_hhmm=request.current_time_hhmm,
        include_ai_reasoning=request.include_ai_reasoning,
    )


@router.post(
    "/parse-smart-tasks",
    response_model=SmartTaskParseResponse,
    summary="Parse one or multiple tasks (with explicit clock ranges like '1pm to 3pm') and register/schedule them",
)
async def parse_smart_tasks(
    request: SmartTaskParseRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from datetime import datetime, timedelta
    from app.api.v1.schedules import CommitBlockItem, CommitBlocksRequest, commit_blocks

    target_d = date.today()
    if request.target_date:
        try:
            target_d = date.fromisoformat(request.target_date)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="target_date must be YYYY-MM-DD",
            )

    tz = request.timezone or current_user.timezone or "Asia/Kolkata"
    items, model_used = await task_understanding_service.parse_smart_tasks(
        text=request.text,
        timezone_name=tz,
        user_id=current_user.id,
    )

    commit_items: list[CommitBlockItem] = []
    created_count = 0

    for item in items:
        if request.manual_priority is not None:
            item.priority = request.manual_priority
        if request.manual_duration_minutes is not None:
            item.duration_minutes = request.manual_duration_minutes
            if item.explicit_start_hhmm:
                sh, sm = map(int, item.explicit_start_hhmm.split(":"))
                end_total = sh * 60 + sm + item.duration_minutes
                eh, em = (end_total // 60) % 24, end_total % 60
                item.explicit_end_hhmm = f"{eh:02d}:{em:02d}"
                item.explicit_time_12h = (
                    f"{task_understanding_service._mins_to_12h(sh * 60 + sm)} - "
                    f"{task_understanding_service._mins_to_12h(end_total)}"
                )

        has_explicit = bool(item.explicit_start_hhmm and item.explicit_end_hhmm)
        will_schedule = bool(request.auto_schedule_explicit and has_explicit)

        if request.auto_create:
            task_desc = (
                f"Time: {item.explicit_time_12h}"
                if item.explicit_time_12h
                else (f"Window: {item.window_time_12h}" if item.window_time_12h else None)
            )
            task_obj = Task(
                user_id=current_user.id,
                title=item.title,
                description=task_desc,
                category=item.category.value,
                priority=item.priority.value,
                cognitive_load=item.cognitive_load.value,
                estimated_duration=item.duration_minutes,
                remaining_effort=item.duration_minutes,
                splittable=(item.duration_minutes >= 60 and not has_explicit),
                min_session_duration=max(15, min(240, min(30, item.duration_minutes))),
                preferred_window=item.preferred_window.value,
                status="inbox",
            )
            db.add(task_obj)
            await db.flush()
            item.task_id = task_obj.id
            created_count += 1

            if will_schedule and item.explicit_start_hhmm and item.explicit_end_hhmm:
                sh, sm = map(int, item.explicit_start_hhmm.split(":"))
                eh, em = map(int, item.explicit_end_hhmm.split(":"))
                start_dt = datetime(target_d.year, target_d.month, target_d.day, sh, sm)
                end_dt = datetime(target_d.year, target_d.month, target_d.day, eh, em)
                if end_dt <= start_dt:
                    end_dt += timedelta(days=1)
                commit_items.append(
                    CommitBlockItem(
                        task_id=task_obj.id,
                        title=item.title,
                        start_at=start_dt,
                        end_at=end_dt,
                    )
                )
        item.scheduled_today = False

    if request.auto_create:
        await db.commit()

    scheduled_count = 0
    if commit_items:
        commit_res = await commit_blocks(
            request=CommitBlocksRequest(
                blocks=commit_items,
                target_date=target_d,
                replace_existing_for_task=True,
            ),
            current_user=current_user,
            db=db,
        )
        if getattr(commit_res, "committed", False):
            committed_task_ids = {b.reference_id for b in getattr(commit_res, "blocks", []) if b.reference_id}
            scheduled_count = len(committed_task_ids) or len(commit_items)
            for item in items:
                if item.task_id in committed_task_ids:
                    item.scheduled_today = True

    if len(items) == 1 and items[0].explicit_time_12h:
        summary = f'Added "{items[0].title}" (requested {items[0].explicit_time_12h})' + (
            " and scheduled for Today."
            if scheduled_count
            else ". Tap Schedule or Plan My Day to place it."
        )
    elif scheduled_count > 0:
        summary = f"Registered {created_count} task(s) and scheduled {scheduled_count} timed task(s) for Today."
    else:
        summary = f"Added {created_count} task(s). Tap Schedule on a task or Plan My Day to assign slots."

    return SmartTaskParseResponse(
        items=items,
        created_count=created_count,
        scheduled_count=scheduled_count,
        summary=summary,
        model_used=model_used,
    )
