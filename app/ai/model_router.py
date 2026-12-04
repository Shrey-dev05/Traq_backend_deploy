from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, FrozenSet, List, Literal, Optional

from app.ai.groq_service import GroqProviderError, GroqService, groq_service
from app.core.logging import logger


class AIOperation(str, Enum):
    """Supported AI capabilities mapped centrally to Groq models and reasoning efforts."""

    SIMPLE_TASK_EXTRACTION = "simple_task_extraction"
    ROUTINE_PARSING = "routine_parsing"
    BASIC_CATEGORIZATION = "basic_categorization"
    DIFFICULTY_CLASSIFICATION = "difficulty_classification"
    COMPLEX_TASK_BREAKDOWN = "complex_task_breakdown"
    URGENT_INTERRUPTION = "urgent_interruption"
    CONFLICT_ANALYSIS = "conflict_analysis"
    AGENT_PLANNING = "agent_planning"
    VOICE_TRANSCRIPTION = "voice_transcription"
    CONNECTIVITY_CHECK_FAST = "connectivity_check_fast"
    CONNECTIVITY_CHECK_PRIMARY = "connectivity_check_primary"


ModelTier = Literal["fast", "primary", "stt"]
ReasoningEffort = Optional[Literal["low", "medium", "high"]]


@dataclass(frozen=True)
class ModelCapabilities:
    """Explicit endpoint parameter capabilities per model family."""

    is_chat_model: bool = True
    is_stt_model: bool = False
    supports_reasoning_effort: bool = False
    allowed_reasoning_efforts: FrozenSet[str] = field(default_factory=frozenset)
    supports_include_reasoning: bool = False
    supports_reasoning_format: bool = False
    supports_json_schema: bool = False
    supports_json_object: bool = True
    supports_tools: bool = True
    supports_parallel_tool_calls: bool = False


@dataclass(frozen=True)
class OperationPolicy:
    """Routing policy definition for an AI capability."""

    operation: AIOperation
    tier: ModelTier
    reasoning_effort: ReasoningEffort = None
    critical: bool = False
    allow_fallback: bool = False
    default_temperature: float = 0.2
    default_max_tokens: int = 512


@dataclass(frozen=True)
class RouteDecision:
    """Resolved runtime model selection and filtered capability metadata."""

    operation: AIOperation
    tier: ModelTier
    model: str
    reasoning_effort: ReasoningEffort
    critical: bool
    allow_fallback: bool
    default_temperature: float
    default_max_tokens: int
    capabilities: ModelCapabilities


@dataclass
class RoutedChatResult:
    """Structured result from a routed chat completion request."""

    operation: AIOperation
    requested_model: str
    executed_model: str
    tier: ModelTier
    reasoning_effort_applied: Optional[str]
    fallback_used: bool
    latency_ms: float
    content: str
    usage: Dict[str, int]
    raw_response: Any = field(repr=False)


def get_model_capabilities(model_name: str) -> ModelCapabilities:
    """
    Determine supported Groq endpoint parameters for a configured model identifier.
    Conservative defaults ensure unsupported parameters are never sent.
    """
    normalized = (model_name or "").strip().lower()

    if "whisper" in normalized:
        return ModelCapabilities(
            is_chat_model=False,
            is_stt_model=True,
            supports_reasoning_effort=False,
            supports_include_reasoning=False,
            supports_reasoning_format=False,
            supports_json_schema=False,
            supports_json_object=False,
            supports_tools=False,
            supports_parallel_tool_calls=False,
        )

    if "gpt-oss" in normalized:
        return ModelCapabilities(
            is_chat_model=True,
            is_stt_model=False,
            supports_reasoning_effort=True,
            allowed_reasoning_efforts=frozenset({"low", "medium", "high"}),
            supports_include_reasoning=True,
            supports_reasoning_format=False,
            supports_json_schema=True,
            supports_json_object=True,
            supports_tools=True,
            supports_parallel_tool_calls=False,
        )

    if normalized.startswith("qwen/"):
        return ModelCapabilities(
            is_chat_model=True,
            is_stt_model=False,
            supports_reasoning_effort=True,
            allowed_reasoning_efforts=frozenset({"none", "default"}),
            supports_include_reasoning=False,
            supports_reasoning_format=True,
            supports_json_schema=True,
            supports_json_object=True,
            supports_tools=True,
            supports_parallel_tool_calls=False,
        )

    if "llama-4" in normalized or "llama-3.3" in normalized or "llama-3.1" in normalized:
        return ModelCapabilities(
            is_chat_model=True,
            is_stt_model=False,
            supports_reasoning_effort=False,
            supports_include_reasoning=False,
            supports_reasoning_format=False,
            supports_json_schema="llama-4" in normalized,
            supports_json_object=True,
            supports_tools=True,
            supports_parallel_tool_calls=False,
        )

    # Unknown custom model configured in env: safest conservative capability set
    return ModelCapabilities(
        is_chat_model=True,
        is_stt_model=False,
        supports_reasoning_effort=False,
        supports_include_reasoning=False,
        supports_reasoning_format=False,
        supports_json_schema=False,
        supports_json_object=True,
        supports_tools=True,
        supports_parallel_tool_calls=False,
    )


DEFAULT_OPERATION_POLICIES: Dict[AIOperation, OperationPolicy] = {
    AIOperation.SIMPLE_TASK_EXTRACTION: OperationPolicy(
        operation=AIOperation.SIMPLE_TASK_EXTRACTION,
        tier="fast",
        reasoning_effort="low",
        critical=False,
        allow_fallback=True,
        default_temperature=0.1,
        default_max_tokens=2048,
    ),
    AIOperation.ROUTINE_PARSING: OperationPolicy(
        operation=AIOperation.ROUTINE_PARSING,
        tier="fast",
        reasoning_effort="medium",
        critical=False,
        allow_fallback=True,
        default_temperature=0.1,
        default_max_tokens=4096,
    ),
    AIOperation.BASIC_CATEGORIZATION: OperationPolicy(
        operation=AIOperation.BASIC_CATEGORIZATION,
        tier="fast",
        reasoning_effort="low",
        critical=False,
        allow_fallback=True,
        default_temperature=0.0,
        default_max_tokens=1536,
    ),
    AIOperation.DIFFICULTY_CLASSIFICATION: OperationPolicy(
        operation=AIOperation.DIFFICULTY_CLASSIFICATION,
        tier="fast",
        reasoning_effort="low",
        critical=False,
        allow_fallback=True,
        default_temperature=0.0,
        default_max_tokens=1536,
    ),
    AIOperation.COMPLEX_TASK_BREAKDOWN: OperationPolicy(
        operation=AIOperation.COMPLEX_TASK_BREAKDOWN,
        tier="primary",
        reasoning_effort="medium",
        critical=True,
        allow_fallback=False,
        default_temperature=0.2,
        default_max_tokens=3072,
    ),
    AIOperation.URGENT_INTERRUPTION: OperationPolicy(
        operation=AIOperation.URGENT_INTERRUPTION,
        tier="primary",
        reasoning_effort="high",
        critical=True,
        allow_fallback=False,
        default_temperature=0.1,
        default_max_tokens=3072,
    ),
    AIOperation.CONFLICT_ANALYSIS: OperationPolicy(
        operation=AIOperation.CONFLICT_ANALYSIS,
        tier="primary",
        reasoning_effort="high",
        critical=True,
        allow_fallback=False,
        default_temperature=0.1,
        default_max_tokens=3072,
    ),
    AIOperation.AGENT_PLANNING: OperationPolicy(
        operation=AIOperation.AGENT_PLANNING,
        tier="primary",
        reasoning_effort="medium",
        critical=True,
        allow_fallback=False,
        default_temperature=0.1,
        default_max_tokens=2048,
    ),
    AIOperation.VOICE_TRANSCRIPTION: OperationPolicy(
        operation=AIOperation.VOICE_TRANSCRIPTION,
        tier="stt",
        reasoning_effort=None,
        critical=True,
        allow_fallback=False,
        default_temperature=0.0,
        default_max_tokens=0,
    ),
    AIOperation.CONNECTIVITY_CHECK_FAST: OperationPolicy(
        operation=AIOperation.CONNECTIVITY_CHECK_FAST,
        tier="fast",
        reasoning_effort="low",
        critical=False,
        allow_fallback=False,
        default_temperature=0.0,
        default_max_tokens=256,
    ),
    AIOperation.CONNECTIVITY_CHECK_PRIMARY: OperationPolicy(
        operation=AIOperation.CONNECTIVITY_CHECK_PRIMARY,
        tier="primary",
        reasoning_effort="low",
        critical=True,
        allow_fallback=False,
        default_temperature=0.0,
        default_max_tokens=256,
    ),
}


class ModelRouter:
    """
    Centralized operation-to-model router for Adaptive Life Scheduler.
    Ensures:
    - Features request capabilities via AIOperation instead of hardcoding models.
    - Unsupported parameters are stripped based on target model capabilities.
    - Critical operations never silently downgrade to lighter models on failure.
    """

    def __init__(
        self,
        service: Optional[GroqService] = None,
        policies: Optional[Dict[AIOperation, OperationPolicy]] = None,
    ):
        self._service = service or groq_service
        self._policies = dict(DEFAULT_OPERATION_POLICIES)
        if policies:
            self._policies.update(policies)

    def _model_for_tier(self, tier: ModelTier) -> str:
        if tier == "primary":
            return self._service.primary_model
        if tier == "stt":
            return self._service.stt_model
        return self._service.fast_model

    def resolve(self, operation: AIOperation) -> RouteDecision:
        if operation not in self._policies:
            raise ValueError(f"Unsupported AI operation: {operation}")

        policy = self._policies[operation]
        model = self._model_for_tier(policy.tier)
        caps = get_model_capabilities(model)

        effective_effort: ReasoningEffort = None
        if (
            caps.is_chat_model
            and caps.supports_reasoning_effort
            and policy.reasoning_effort is not None
            and policy.reasoning_effort in caps.allowed_reasoning_efforts
        ):
            effective_effort = policy.reasoning_effort

        # Safety invariant: critical operations can never silently downgrade
        allow_fallback = False if policy.critical else policy.allow_fallback

        return RouteDecision(
            operation=operation,
            tier=policy.tier,
            model=model,
            reasoning_effort=effective_effort,
            critical=policy.critical,
            allow_fallback=allow_fallback,
            default_temperature=policy.default_temperature,
            default_max_tokens=policy.default_max_tokens,
            capabilities=caps,
        )

    def filter_chat_params(
        self,
        model: str,
        raw_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Strip any request parameters that are unsupported by the selected model
        or endpoint before dispatching to Groq.
        """
        caps = get_model_capabilities(model)
        if not caps.is_chat_model:
            raise ValueError(f"Model '{model}' is not a chat completion model.")

        filtered = dict(raw_params)

        # Handle reasoning_effort
        effort = filtered.get("reasoning_effort")
        if not caps.supports_reasoning_effort or (
            effort is not None and effort not in caps.allowed_reasoning_efforts
        ):
            filtered.pop("reasoning_effort", None)

        # Handle include_reasoning / reasoning_format
        if not caps.supports_include_reasoning:
            filtered.pop("include_reasoning", None)
        if not caps.supports_reasoning_format:
            filtered.pop("reasoning_format", None)

        # Handle parallel_tool_calls
        if not caps.supports_parallel_tool_calls:
            filtered.pop("parallel_tool_calls", None)

        # Handle tools
        if not caps.supports_tools:
            filtered.pop("tools", None)
            filtered.pop("tool_choice", None)

        # Handle response_format compatibility
        resp_fmt = filtered.get("response_format")
        if isinstance(resp_fmt, dict):
            fmt_type = resp_fmt.get("type")
            if fmt_type == "json_schema" and not caps.supports_json_schema:
                if caps.supports_json_object:
                    filtered["response_format"] = {"type": "json_object"}
                else:
                    filtered.pop("response_format", None)
            elif fmt_type == "json_object" and not caps.supports_json_object:
                filtered.pop("response_format", None)

        return filtered

    def get_routing_table(self) -> List[Dict[str, Any]]:
        """Return a non-sensitive diagnostic view of all configured AI routing rules."""
        rows: List[Dict[str, Any]] = []
        for op in AIOperation:
            decision = self.resolve(op)
            rows.append(
                {
                    "operation": decision.operation.value,
                    "tier": decision.tier,
                    "model": decision.model,
                    "reasoning_effort": decision.reasoning_effort,
                    "critical": decision.critical,
                    "allow_fallback": decision.allow_fallback,
                    "supports_structured_outputs": decision.capabilities.supports_json_schema,
                    "supports_tools": decision.capabilities.supports_tools,
                }
            )
        return rows

    async def execute_chat(
        self,
        operation: AIOperation,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        include_reasoning: Optional[bool] = None,
        reasoning_effort_override: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> RoutedChatResult:
        """
        Route a chat capability request to the appropriate model with parameter
        filtering and strict non-downgrade guarantees for critical operations.
        """
        decision = self.resolve(operation)
        if not decision.capabilities.is_chat_model:
            raise ValueError(
                f"Operation '{operation.value}' targets non-chat model '{decision.model}'."
            )

        requested_effort = (
            reasoning_effort_override
            if reasoning_effort_override is not None
            else decision.reasoning_effort
        )
        candidate_params: Dict[str, Any] = {
            "temperature": decision.default_temperature if temperature is None else temperature,
            "max_completion_tokens": (
                decision.default_max_tokens
                if max_completion_tokens is None
                else max_completion_tokens
            ),
            "response_format": response_format,
            "tools": tools,
            "tool_choice": tool_choice,
            "reasoning_effort": requested_effort,
            "include_reasoning": include_reasoning,
        }
        # Drop None values before capability filtering
        candidate_params = {k: v for k, v in candidate_params.items() if v is not None}
        filtered_params = self.filter_chat_params(decision.model, candidate_params)

        started = time.perf_counter()
        executed_model = decision.model
        fallback_used = False

        def _extract_content(resp_obj: Any) -> str:
            if getattr(resp_obj, "choices", None):
                msg_obj = resp_obj.choices[0].message
                return (getattr(msg_obj, "content", None) or "").strip()
            return ""

        def _extract_tool_calls(resp_obj: Any) -> Any:
            if getattr(resp_obj, "choices", None):
                msg_obj = resp_obj.choices[0].message
                return getattr(msg_obj, "tool_calls", None)
            return None

        def _fallback_candidates() -> List[str]:
            if decision.tier == "fast":
                raw_candidates = [self._service.primary_model, "llama-3.3-70b-versatile"]
            else:
                raw_candidates = [self._service.fast_model, "llama-3.3-70b-versatile"]
            seen: set[str] = {decision.model}
            ordered: List[str] = []
            for cand in raw_candidates:
                if cand and cand not in seen:
                    seen.add(cand)
                    ordered.append(cand)
            return ordered

        try:
            raw_resp = await self._service.chat_completion(
                messages=messages,
                model=decision.model,
                timeout=timeout,
                user_id=user_id,
                **filtered_params,
            )
            # Recover if reasoning model spent max_completion_tokens without final text content
            if not _extract_content(raw_resp) and not _extract_tool_calls(raw_resp):
                boost_params = dict(filtered_params)
                boost_params["max_completion_tokens"] = max(
                    int(boost_params.get("max_completion_tokens") or 2048),
                    4096,
                )
                if "reasoning_effort" in boost_params:
                    boost_params["reasoning_effort"] = "low"
                logger.warning(
                    "Operation %s returned empty content on %s; retrying once with boosted token budget.",
                    operation.value,
                    decision.model,
                )
                raw_resp = await self._service.chat_completion(
                    messages=messages,
                    model=decision.model,
                    timeout=timeout,
                    user_id=user_id,
                    **boost_params,
                )
                filtered_params = boost_params
        except GroqProviderError as exc:
            # Retry once on the SAME model using json_object if Groq strict json_schema decoding failed
            resp_fmt = filtered_params.get("response_format")
            if (
                exc.error_code == "json_validate_failed"
                and isinstance(resp_fmt, dict)
                and resp_fmt.get("type") == "json_schema"
                and decision.capabilities.supports_json_object
            ):
                logger.warning(
                    "Operation %s hit Groq json_validate_failed on %s; retrying same model with json_object.",
                    operation.value,
                    decision.model,
                )
                json_obj_params = dict(filtered_params)
                json_obj_params["response_format"] = {"type": "json_object"}
                json_obj_params["max_completion_tokens"] = max(
                    int(json_obj_params.get("max_completion_tokens") or 2048),
                    4096,
                )
                import json as _json

                schema_hint = _json.dumps(resp_fmt.get("json_schema", {}).get("schema", {}))
                retry_messages = list(messages) + [
                    {
                        "role": "system",
                        "content": (
                            "Output MUST be a single valid JSON object with ALL required keys matching this exact JSON schema (use the exact property names, no wrapper objects): "
                            + schema_hint
                        ),
                    }
                ]
                raw_resp = await self._service.chat_completion(
                    messages=retry_messages,
                    model=decision.model,
                    timeout=timeout,
                    user_id=user_id,
                    **json_obj_params,
                )
                filtered_params = json_obj_params
            else:
                # Critical operations NEVER silently downgrade; also never fallback on auth, bad request, or quota
                non_fallback_codes = {
                    "auth_error",
                    "permission_denied",
                    "bad_request",
                    "json_validate_failed",
                    "client_error",
                    "quota_exceeded",
                }
                if decision.critical or not decision.allow_fallback or exc.error_code in non_fallback_codes:
                    logger.warning(
                        "Operation %s failed on %s (critical=%s, no downgrade): %s",
                        operation.value,
                        decision.model,
                        decision.critical,
                        exc.message,
                    )
                    raise

                # Ordered multi-model fallback path for non-critical operations (e.g. fast -> primary -> llama-3.3)
                candidates = _fallback_candidates()
                if not candidates:
                    raise
                last_exc: Exception = exc
                raw_resp = None
                for fallback_model in candidates:
                    logger.warning(
                        "Non-critical operation %s falling back from %s to %s (%s)",
                        operation.value,
                        decision.model,
                        fallback_model,
                        exc.error_code,
                    )
                    try:
                        fallback_params = self.filter_chat_params(fallback_model, candidate_params)
                        fb_messages = messages
                        if (
                            isinstance(candidate_params.get("response_format"), dict)
                            and candidate_params["response_format"].get("type") == "json_schema"
                            and isinstance(fallback_params.get("response_format"), dict)
                            and fallback_params["response_format"].get("type") == "json_object"
                        ):
                            import json as _json
                            schema_hint = _json.dumps(
                                candidate_params["response_format"].get("json_schema", {}).get("schema", {})
                            )
                            fb_messages = list(messages) + [
                                {
                                    "role": "system",
                                    "content": (
                                        "Output MUST be a single valid JSON object matching this exact schema: "
                                        + schema_hint
                                    ),
                                }
                            ]
                        raw_resp = await self._service.chat_completion(
                            messages=fb_messages,
                            model=fallback_model,
                            timeout=timeout,
                            user_id=user_id,
                            **fallback_params,
                        )
                        executed_model = fallback_model
                        fallback_used = True
                        filtered_params = fallback_params
                        break
                    except GroqProviderError as fb_exc:
                        last_exc = fb_exc
                        if fb_exc.error_code in {"auth_error", "permission_denied", "quota_exceeded"}:
                            raise
                if raw_resp is None:
                    raise last_exc

        # If a non-critical model still produced empty text (without tools), try backup model cleanly
        if (
            not _extract_content(raw_resp)
            and not _extract_tool_calls(raw_resp)
            and not decision.critical
            and decision.allow_fallback
        ):
            for fallback_model in _fallback_candidates():
                if fallback_model == executed_model:
                    continue
                try:
                    fallback_params = self.filter_chat_params(fallback_model, candidate_params)
                    fb_resp = await self._service.chat_completion(
                        messages=messages,
                        model=fallback_model,
                        timeout=timeout,
                        user_id=user_id,
                        **fallback_params,
                    )
                    if _extract_content(fb_resp):
                        raw_resp = fb_resp
                        executed_model = fallback_model
                        fallback_used = True
                        filtered_params = fallback_params
                        break
                except GroqProviderError:
                    continue

        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        content = _extract_content(raw_resp)

        usage_obj = getattr(raw_resp, "usage", None)
        usage: Dict[str, int] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }

        return RoutedChatResult(
            operation=operation,
            requested_model=decision.model,
            executed_model=getattr(raw_resp, "model", executed_model) or executed_model,
            tier=decision.tier,
            reasoning_effort_applied=filtered_params.get("reasoning_effort"),
            fallback_used=fallback_used,
            latency_ms=latency_ms,
            content=content,
            usage=usage,
            raw_response=raw_resp,
        )


model_router = ModelRouter()
