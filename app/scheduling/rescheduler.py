from datetime import date, datetime, timezone
import json
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.prompts import (
    CONFLICT_ANALYSIS_SYSTEM_PROMPT,
    URGENT_INTERRUPTION_SYSTEM_PROMPT,
)
from app.ai.task_understanding import (
    TaskUnderstandingService,
    build_strict_json_schema,
    parse_and_validate_json,
    task_understanding_service,
)
from app.models.task import Task
from app.models.user import User, UserPreference
from app.schemas.ai import (
    AIHandleInterruptionResponse,
    AIRescheduleProposalResponse,
    ConflictAnalysisLLMOutput,
    InterruptionLLMOutput,
)
from app.scheduling.constraints import build_sleep_windows
from app.services.adaptation_service import adaptation_service
from app.services.schedule_validator import schedule_validator


class AIReschedulerService:
    """
    Stage 5 bridge connecting Groq AI reasoning (urgent interruption interpretation
    and conflict analysis) with deterministic OR-Tools optimization and validation.
    """

    def __init__(
        self,
        router: Optional[ModelRouter] = None,
        understanding_svc: Optional[TaskUnderstandingService] = None,
    ):
        self._router = router or model_router
        self._understanding = understanding_svc or task_understanding_service

    async def interpret_interruption(
        self,
        text: str,
        reference_datetime: Optional[datetime] = None,
        timezone_name: str = "UTC",
        user_id: Optional[str] = None,
    ) -> tuple[InterruptionLLMOutput, str]:
        ref_dt = reference_datetime or datetime.now(timezone.utc)
        user_payload = json.dumps(
            {
                "interruption_text": text.strip(),
                "reference_datetime": ref_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                "timezone": timezone_name,
            }
        )
        routed = await self._router.execute_chat(
            operation=AIOperation.URGENT_INTERRUPTION,
            messages=[
                {"role": "system", "content": URGENT_INTERRUPTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(
                InterruptionLLMOutput, "urgent_interruption"
            ),
            max_completion_tokens=3072,
            user_id=user_id,
        )
        parsed = parse_and_validate_json(routed.content, InterruptionLLMOutput)
        return parsed, routed.executed_model

    async def analyze_conflict(
        self,
        violations: List[str],
        context_summary: str,
        user_id: Optional[str] = None,
    ) -> tuple[ConflictAnalysisLLMOutput, str]:
        user_payload = json.dumps(
            {
                "hard_constraint_violations": violations,
                "context": context_summary,
            }
        )
        routed = await self._router.execute_chat(
            operation=AIOperation.CONFLICT_ANALYSIS,
            messages=[
                {"role": "system", "content": CONFLICT_ANALYSIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(
                ConflictAnalysisLLMOutput, "conflict_analysis"
            ),
            max_completion_tokens=3072,
            user_id=user_id,
        )
        parsed = parse_and_validate_json(routed.content, ConflictAnalysisLLMOutput)
        return parsed, routed.executed_model

    async def handle_interruption(
        self,
        db: AsyncSession,
        user: User,
        text: str,
        target_date: Optional[date] = None,
        idempotency_key: Optional[str] = None,
    ) -> AIHandleInterruptionResponse:
        interpretation, model_used = await self.interpret_interruption(
            text=text,
            timezone_name=user.timezone or "UTC",
            user_id=user.id,
        )

        dur = interpretation.duration_minutes or 30
        parsed_override: Dict[str, Any] = {
            "title": interpretation.title,
            "duration_minutes": dur,
            "specific_start_str": interpretation.start_time_hhmm,
            "deadline_str": interpretation.deadline_hhmm,
            "is_fixed_appointment": interpretation.is_fixed_appointment,
            "raw_text": text.strip(),
        }

        proposal = await adaptation_service.propose_adaptation(
            db=db,
            user=user,
            interruption_text=text,
            idempotency_key=idempotency_key,
            target_date=target_date,
            parsed_override=parsed_override,
        )

        # Independent hard-constraint verification of proposed after_blocks
        pref_res = await db.execute(
            select(UserPreference).where(UserPreference.user_id == user.id)
        )
        prefs = pref_res.scalar_one_or_none()
        sleep_start = prefs.default_sleep_start if prefs else "23:00"
        sleep_end = prefs.default_sleep_end if prefs else "07:00"
        t_date = target_date or datetime.now(timezone.utc).date()
        sleep_windows = build_sleep_windows(
            t_date, t_date, sleep_start, sleep_end, tzinfo=timezone.utc
        )

        is_valid, violations = schedule_validator.validate_schedule(
            blocks=proposal.diff.after_blocks,
            sleep_windows=sleep_windows,
            task_dependencies={},
            task_deadlines={},
            backlog_task_ids=set(),
            user_timezone=user.timezone,
        )

        if not is_valid:
            conflict_out, _ = await self.analyze_conflict(
                violations=violations,
                context_summary=f"Interruption '{interpretation.title}' ({dur}m) at {interpretation.start_time_hhmm or 'next slot'}",
                user_id=user.id,
            )
            proposal.diff.is_feasible = False
            proposal.diff.conflict_explanation = conflict_out.conflict_explanation
            proposal.diff.resolution_options = conflict_out.resolution_options

        return AIHandleInterruptionResponse(
            interpretation=interpretation,
            proposal=proposal,
            model_used=model_used,
        )

    async def generate_reschedule_proposal(
        self,
        db: AsyncSession,
        user: User,
        instruction: Optional[str] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        apply_minimum_disruption: bool = True,
    ) -> AIRescheduleProposalResponse:
        models_used: List[str] = []
        extracted_task = None
        created_task_id: Optional[str] = None

        if instruction and instruction.strip():
            extracted_task = await self._understanding.understand_task(
                text=instruction,
                timezone_name=user.timezone or "UTC",
                user_id=user.id,
            )
            models_used.append(extracted_task.model_used)

            # Persist only when duration is explicitly known or confirmation is not required
            if extracted_task.duration_minutes is not None or not extracted_task.requires_confirmation:
                dur = extracted_task.duration_minutes or 60
                new_task = Task(
                    user_id=user.id,
                    title=extracted_task.task_name,
                    description=extracted_task.description,
                    category=extracted_task.category.value,
                    priority=extracted_task.mapped_priority.value,
                    cognitive_load=extracted_task.mapped_cognitive_load.value,
                    estimated_duration=dur,
                    remaining_effort=dur,
                    deadline=extracted_task.deadline,
                    splittable=extracted_task.splittable,
                    min_session_duration=extracted_task.minimum_session_minutes or 30,
                    preferred_window=extracted_task.preferred_window.value,
                    status="inbox",
                )
                db.add(new_task)
                await db.commit()
                await db.refresh(new_task)
                created_task_id = new_task.id

        from app.services.optimizer_service import scheduling_optimizer

        eff_start = start_date or date.today()
        schedule_proposal = await scheduling_optimizer.generate_schedule(
            db=db,
            user=user,
            start_date=eff_start,
            end_date=end_date,
            apply_minimum_disruption=apply_minimum_disruption,
        )

        conflict_analysis: Optional[ConflictAnalysisLLMOutput] = None
        if schedule_proposal.unscheduled_task_count > 0:
            reasons = [
                f"{u.title} ({u.estimated_duration}m, {u.priority}): {u.reason}"
                for u in schedule_proposal.unscheduled_tasks
            ]
            conflict_analysis, conflict_model = await self.analyze_conflict(
                violations=reasons,
                context_summary=f"OR-Tools scheduled {schedule_proposal.scheduled_task_count} block(s) with {schedule_proposal.unscheduled_task_count} overflow task(s).",
                user_id=user.id,
            )
            models_used.append(conflict_model)

        return AIRescheduleProposalResponse(
            extracted_task=extracted_task,
            created_task_id=created_task_id,
            schedule_proposal=schedule_proposal,
            conflict_analysis=conflict_analysis,
            models_used=list(dict.fromkeys(models_used)),
        )


ai_rescheduler_service = AIReschedulerService()
