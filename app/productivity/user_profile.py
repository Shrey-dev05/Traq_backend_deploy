import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.task_understanding import build_strict_json_schema, parse_and_validate_json
from app.models.productivity import ProductivityProfile
from app.models.task import Task
from app.models.user import User
from app.productivity.prediction import productivity_predictor
from app.services.calibration_service import calibration_service

FEEDBACK_INTERPRETATION_SYSTEM_PROMPT = """You are the personalization feedback analyst for Adaptive Life Scheduler.
Interpret the user's reflection on why tasks took longer, got postponed, or felt smooth.
Respect rest, recovery, and sustainable pacing — never equate sheer task volume with productivity.

RULES:
1. Classify `detected_pattern` as one of: underestimation, overestimation, circadian_mismatch, oversized_task, external_blocker, sustainable_pace.
2. Provide a concise `summary` (1-2 sentences).
3. Suggest `recommended_action`: none, adjust_peak_window, recommend_breakdown, add_buffer, or reduce_daily_load.
4. Provide 1 to 3 short, empathetic `actionable_tips`.
5. Return ONLY valid JSON matching the exact schema."""


class FeedbackInterpretationLLM(BaseModel):
    detected_pattern: str = Field(..., min_length=3, max_length=64)
    summary: str = Field(..., min_length=5, max_length=400)
    recommended_action: str = Field(..., min_length=3, max_length=64)
    actionable_tips: List[str] = Field(..., min_length=1, max_length=3)


class UserPersonalizationService:
    """
    Stage 7 Personalized Profile & Feedback Interpreter.
    Combines durable PostgreSQL/SQLite metrics, empirical predictions, and Groq
    reasoning to explain user productivity patterns and trigger task breakdowns.
    """

    def __init__(self, router: Optional[ModelRouter] = None):
        self._router = router or model_router

    async def get_personalization_snapshot(
        self,
        db: AsyncSession,
        user: User,
    ) -> Dict[str, Any]:
        profile = await calibration_service.get_or_create_profile(db, user)
        overall_bias, overall_samples = await productivity_predictor.fit_duration_bias(db, user)
        deep_bias, deep_samples = await productivity_predictor.fit_duration_bias(
            db, user, cognitive_load="deep_work"
        )
        learned_windows = await productivity_predictor.learn_preferred_windows(db, user)
        realism = await productivity_predictor.evaluate_workload_realism(db, user)

        return {
            "chronotype": profile.chronotype,
            "energy_peak_window": f"{profile.energy_peak_start} - {profile.energy_peak_end}",
            "overall_bias_multiplier": overall_bias,
            "deep_work_bias_multiplier": deep_bias,
            "historical_sample_count": overall_samples,
            "deep_work_sample_count": deep_samples,
            "learned_category_windows": {
                k: {
                    "recommended_window": v.recommended_window,
                    "completed_sessions": v.completed_sessions,
                    "confidence": v.confidence,
                }
                for k, v in learned_windows.items()
            },
            "workload_realism": realism,
            "accuracy_summary": calibration_service.generate_accuracy_summary(profile),
        }

    async def interpret_user_feedback(
        self,
        db: AsyncSession,
        user: User,
        feedback_text: str,
        task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        task_context = None
        if task_id:
            res = await db.execute(
                select(Task).where(Task.id == task_id, Task.user_id == user.id)
            )
            task = res.scalar_one_or_none()
            if task:
                task_context = {
                    "title": task.title,
                    "estimated_duration": task.estimated_duration,
                    "postponement_count": task.postponement_count,
                    "cognitive_load": task.cognitive_load,
                }

        snapshot = await self.get_personalization_snapshot(db, user)
        payload = json.dumps(
            {
                "feedback_text": feedback_text.strip(),
                "task_context": task_context,
                "chronotype": snapshot["chronotype"],
                "overall_bias_multiplier": snapshot["overall_bias_multiplier"],
                "overloaded": not snapshot["workload_realism"]["is_realistic"],
            }
        )

        routed = await self._router.execute_chat(
            operation=AIOperation.BASIC_CATEGORIZATION,
            messages=[
                {"role": "system", "content": FEEDBACK_INTERPRETATION_SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ],
            response_format=build_strict_json_schema(
                FeedbackInterpretationLLM, "feedback_interpretation"
            ),
            max_completion_tokens=1536,
            user_id=user.id,
        )
        parsed = parse_and_validate_json(routed.content, FeedbackInterpretationLLM)

        return {
            "interpretation": parsed.model_dump(),
            "model_used": routed.executed_model,
            "personalization_snapshot": snapshot,
        }


user_personalization_service = UserPersonalizationService()
