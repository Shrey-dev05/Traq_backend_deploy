import json
from typing import Optional

from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.prompts import TASK_CLASSIFIER_SYSTEM_PROMPT
from app.ai.task_understanding import build_strict_json_schema, parse_and_validate_json
from app.schemas.ai import TaskClassifyLLMOutput, TaskClassifyResponse
from app.schemas.task import CognitiveLoad, TaskCategory, TaskPriority


class TaskClassifierService:
    """
    Stage 3 task difficulty, cognitive-load, and category classifier routed via ModelRouter.
    """

    def __init__(self, router: Optional[ModelRouter] = None):
        self._router = router or model_router

    async def classify_task(
        self,
        title: str,
        description: Optional[str] = None,
        estimated_duration: Optional[int] = None,
        user_id: Optional[str] = None,
    ) -> TaskClassifyResponse:
        user_payload = json.dumps(
            {
                "title": title.strip(),
                "description": (description or "").strip() or None,
                "estimated_duration": estimated_duration,
            }
        )

        routed = await self._router.execute_chat(
            operation=AIOperation.DIFFICULTY_CLASSIFICATION,
            messages=[
                {"role": "system", "content": TASK_CLASSIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            response_format=build_strict_json_schema(TaskClassifyLLMOutput, "task_classification"),
            max_completion_tokens=1536,
            user_id=user_id,
        )

        parsed = parse_and_validate_json(routed.content, TaskClassifyLLMOutput)

        return TaskClassifyResponse(
            category=TaskCategory(parsed.category),
            difficulty=parsed.difficulty,
            cognitive_load=CognitiveLoad(parsed.cognitive_load),
            recommended_priority=TaskPriority(parsed.recommended_priority),
            splittable_recommended=parsed.splittable_recommended,
            minimum_session_minutes=parsed.minimum_session_minutes,
            rationale=parsed.rationale,
            model_used=routed.executed_model,
        )


task_classifier_service = TaskClassifierService()
