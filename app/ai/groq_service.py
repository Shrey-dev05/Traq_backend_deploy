import asyncio
from collections import OrderedDict
from contextvars import ContextVar, Token
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Tuple

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from app.ai.reliability import (
    AIQuotaTracker,
    QuotaExceededError,
    RetryConfig,
    ai_quota_tracker,
    compute_backoff_delay,
)
from app.core.config import settings
from app.core.logging import logger
from app.core.security import mask_api_key

_PLACEHOLDER_PREFIXES = ("your_", "replace_", "placeholder", "changeme", "example")
_request_groq_api_key_ctx: ContextVar[Optional[str]] = ContextVar(
    "request_groq_api_key_ctx", default=None
)


def set_request_groq_api_key(api_key: Optional[str]) -> Token:
    """Bind the active authenticated user's Groq API key for the current async request."""
    cleaned = (api_key or "").strip() or None
    return _request_groq_api_key_ctx.set(cleaned)


def reset_request_groq_api_key(token: Token) -> None:
    """Restore previous request-scoped Groq API key context after request completion."""
    _request_groq_api_key_ctx.reset(token)


def get_request_groq_api_key() -> Optional[str]:
    """Return the active request-scoped user Groq API key if set."""
    return _request_groq_api_key_ctx.get()


def sanitize_sensitive_text(text: str) -> str:
    """Redact API keys and bearer tokens from strings before logging or returning errors."""
    if not text:
        return ""
    scrubbed = re.sub(r"gsk_[A-Za-z0-9_\-]+", "[REDACTED_GROQ_KEY]", text)
    scrubbed = re.sub(r"(?i)bearer\s+[A-Za-z0-9_\-\.]+", "Bearer [REDACTED]", scrubbed)
    return scrubbed


def _extract_total_tokens(response: Any) -> int:
    """Safely extract token usage across chat or transcription responses."""
    usage_obj = getattr(response, "usage", None)
    if usage_obj is None:
        return 0
    total = getattr(usage_obj, "total_tokens", None)
    if total is not None:
        return int(total or 0)
    prompt = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    return prompt + completion


class GroqConfigurationError(Exception):
    """Raised when server-side Groq configuration is missing or invalid."""


class GroqProviderError(Exception):
    """Sanitized upstream Groq provider error safe for backend handling and HTTP responses."""

    def __init__(
        self,
        status_code: int,
        message: str,
        retry_after: Optional[str] = None,
        error_code: Optional[str] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.message = sanitize_sensitive_text(message)
        self.retry_after = retry_after
        self.error_code = error_code


_MAX_USER_API_KEYS = 256


class GroqService:
    """
    Centralized server-side client for Groq hosted inference.
    Reads credentials and model defaults strictly from server environment settings.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        fast_model: Optional[str] = None,
        stt_model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        retry_config: Optional[RetryConfig] = None,
        quota_tracker: Optional[AIQuotaTracker] = None,
    ):
        self._api_key_override = api_key
        self._primary_model_override = primary_model
        self._fast_model_override = fast_model
        self._stt_model_override = stt_model
        self._timeout_override = timeout_seconds
        self._retry_config_override = retry_config
        self._quota_tracker = quota_tracker or ai_quota_tracker
        self._user_api_keys: "OrderedDict[str, str]" = OrderedDict()

    def set_user_api_key(self, user_id: Optional[str], api_key: Optional[str]) -> None:
        """Cache or clear an authenticated user's custom Groq API key in bounded memory."""
        if not user_id:
            return
        cleaned = (api_key or "").strip()
        if cleaned:
            self._user_api_keys[user_id] = cleaned
            self._user_api_keys.move_to_end(user_id)
            while len(self._user_api_keys) > _MAX_USER_API_KEYS:
                self._user_api_keys.popitem(last=False)
        else:
            self._user_api_keys.pop(user_id, None)

    def clear_user_api_key(self, user_id: Optional[str]) -> None:
        if user_id:
            self._user_api_keys.pop(user_id, None)

    @property
    def retry_config(self) -> RetryConfig:
        if self._retry_config_override is not None:
            return self._retry_config_override
        return RetryConfig.from_settings()

    @property
    def quota_tracker(self) -> AIQuotaTracker:
        return self._quota_tracker

    @staticmethod
    def _is_valid_key_string(raw: Optional[str]) -> bool:
        key = (raw or "").strip()
        if not key:
            return False
        lowered = key.lower()
        return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)

    def resolve_api_key(
        self,
        user_id: Optional[str] = None,
    ) -> Tuple[Optional[str], Literal["override", "user", "server", "none"]]:
        """Resolve effective Groq API key in priority order: explicit override > user key > server default."""
        if self._api_key_override is not None:
            cleaned = self._api_key_override.strip()
            if self._is_valid_key_string(cleaned):
                return cleaned, "override"
            return None, "none"

        ctx_key = get_request_groq_api_key()
        if ctx_key and self._is_valid_key_string(ctx_key):
            return ctx_key.strip(), "user"

        if user_id and user_id in self._user_api_keys:
            user_key = self._user_api_keys.get(user_id)
            if self._is_valid_key_string(user_key):
                return user_key.strip(), "user"

        if self._is_valid_key_string(settings.GROQ_API_KEY):
            return settings.GROQ_API_KEY.strip(), "server"

        return None, "none"

    @property
    def api_key(self) -> Optional[str]:
        resolved, _ = self.resolve_api_key()
        return resolved

    @property
    def primary_model(self) -> str:
        return self._primary_model_override or settings.GROQ_PRIMARY_MODEL

    @property
    def fast_model(self) -> str:
        return self._fast_model_override or settings.GROQ_FAST_MODEL

    @property
    def stt_model(self) -> str:
        return self._stt_model_override or settings.GROQ_STT_MODEL

    @property
    def timeout_seconds(self) -> float:
        if self._timeout_override is not None:
            return self._timeout_override
        return settings.GROQ_TIMEOUT_SECONDS

    def is_configured(self, user_id: Optional[str] = None) -> bool:
        resolved, _ = self.resolve_api_key(user_id=user_id)
        return bool(resolved)

    def get_status(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Return non-sensitive Groq integration configuration metadata."""
        resolved, source = self.resolve_api_key(user_id=user_id)
        effective_source: Literal["user", "server", "none"] = (
            "user" if source in ("user", "override") and resolved else ("server" if source == "server" else "none")
        )
        return {
            "provider": "groq",
            "configured": bool(resolved),
            "key_source": effective_source,
            "has_custom_groq_key": effective_source == "user",
            "key_preview": mask_api_key(resolved) if effective_source == "user" else None,
            "primary_model": self.primary_model,
            "fast_model": self.fast_model,
            "stt_model": self.stt_model,
            "timeout_seconds": self.timeout_seconds,
        }

    def _build_client(self, timeout: Optional[float] = None, user_id: Optional[str] = None) -> AsyncGroq:
        resolved_key, _ = self.resolve_api_key(user_id=user_id)
        if not resolved_key:
            raise GroqConfigurationError(
                "Groq API key is not configured. Please add your Groq API key in Account & Tools."
            )
        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        return AsyncGroq(
            api_key=resolved_key,
            timeout=effective_timeout,
            max_retries=0,
        )

    def _map_and_classify_error(
        self,
        exc: Exception,
        model: str,
        context: str = "chat",
        key_source: str = "server",
    ) -> Tuple[GroqProviderError, bool, Optional[str]]:
        """
        Convert a Groq SDK exception into (GroqProviderError, retryable, retry_after_header).
        400 / 401 / 403 / 404 / 422 are non-retryable; 408 / 429 / 503 / 504 / 5xx are retryable.
        """
        service_label = "Speech" if context == "stt" else "AI"

        if isinstance(exc, AuthenticationError):
            logger.warning("Groq %s authentication failed (key_source=%s).", context, key_source)
            if key_source in ("user", "override"):
                msg = "Invalid Groq API key. Please check your Groq API key in Account & Tools."
            else:
                msg = (
                    "AI speech authentication failed. Check Groq API key configuration."
                    if context == "stt"
                    else "AI provider authentication failed. Check Groq API key configuration."
                )
            return GroqProviderError(502, msg, error_code="auth_error"), False, None

        if isinstance(exc, PermissionDeniedError):
            logger.warning("Groq %s permission denied for model %s.", context, model)
            return (
                GroqProviderError(
                    502,
                    "AI provider rejected access to the requested model.",
                    error_code="permission_denied",
                ),
                False,
                None,
            )

        if isinstance(exc, RateLimitError):
            retry_after = None
            if getattr(exc, "response", None) is not None:
                retry_after = exc.response.headers.get("retry-after")
            logger.warning("Groq %s rate limit hit for model %s.", context, model)
            msg = (
                "Speech service rate limit exceeded. Please retry shortly."
                if context == "stt"
                else "AI provider rate limit exceeded. Please retry shortly."
            )
            return (
                GroqProviderError(429, msg, retry_after=retry_after, error_code="rate_limit"),
                True,
                retry_after,
            )

        if isinstance(exc, APITimeoutError):
            logger.warning("Groq %s timed out for model %s.", context, model)
            msg = (
                "Speech transcription timed out."
                if context == "stt"
                else "AI provider request timed out."
            )
            return GroqProviderError(504, msg, error_code="timeout"), True, None

        if isinstance(exc, APIConnectionError):
            logger.warning("Groq %s connection failed for model %s.", context, model)
            msg = (
                "Unable to reach the speech transcription provider."
                if context == "stt"
                else "Unable to reach the AI provider."
            )
            return GroqProviderError(503, msg, error_code="connection"), True, None

        if isinstance(exc, BadRequestError):
            raw_sanitized = sanitize_sensitive_text(str(exc))
            logger.warning(
                "Groq %s rejected request for model %s: %s",
                context,
                model,
                raw_sanitized,
            )
            is_json_schema_err = (
                "json_validate_failed" in raw_sanitized
                or "max completion tokens reached" in raw_sanitized
            )
            err_code = "json_validate_failed" if is_json_schema_err else "bad_request"
            msg = (
                "Audio payload could not be transcribed. Verify format and audio quality."
                if context == "stt"
                else "AI provider could not satisfy structured output constraints for this input."
                if is_json_schema_err
                else "AI provider rejected the request parameters."
            )
            return GroqProviderError(400, msg, error_code=err_code), False, None

        if isinstance(exc, APIStatusError):
            raw_status = getattr(exc, "status_code", None)
            logger.warning("Groq %s status error (%s) for model %s.", context, raw_status, model)
            if raw_status == 429:
                retry_after = None
                if getattr(exc, "response", None) is not None:
                    retry_after = exc.response.headers.get("retry-after")
                return (
                    GroqProviderError(
                        429,
                        f"{service_label} provider rate limit exceeded. Please retry shortly.",
                        retry_after=retry_after,
                        error_code="rate_limit",
                    ),
                    True,
                    retry_after,
                )
            if raw_status in (408, 409) or (isinstance(raw_status, int) and raw_status >= 500):
                return (
                    GroqProviderError(
                        502,
                        f"{service_label} provider temporarily unavailable.",
                        error_code="upstream_5xx",
                    ),
                    True,
                    None,
                )
            if raw_status in (401, 403):
                return (
                    GroqProviderError(
                        502,
                        "AI provider rejected credentials or model access.",
                        error_code="auth_error",
                    ),
                    False,
                    None,
                )
            if raw_status in (400, 404, 422):
                return (
                    GroqProviderError(
                        400,
                        "AI provider rejected the request parameters.",
                        error_code="client_error",
                    ),
                    False,
                    None,
                )
            return (
                GroqProviderError(
                    502,
                    "AI provider returned an unexpected error.",
                    error_code="status_error",
                ),
                False,
                None,
            )

        logger.error(
            "Unexpected error calling Groq %s: %s",
            context,
            sanitize_sensitive_text(str(exc)),
        )
        msg = (
            "Speech transcription could not be completed."
            if context == "stt"
            else "AI request could not be completed."
        )
        return GroqProviderError(502, msg, error_code="unexpected_error"), False, None

    async def _execute_with_reliability(
        self,
        invoke_fn: Callable[[AsyncGroq], Awaitable[Any]],
        model: str,
        context: str = "chat",
        user_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """
        Enforce pre-request quotas, per-request timeout, bounded exponential backoff + jitter
        for retryable errors only, and sanitized usage/error tracking.
        """
        _, key_source = self.resolve_api_key(user_id=user_id)
        try:
            self.quota_tracker.check_quota(
                user_id=user_id,
                skip_org_quota=(key_source == "user"),
            )
        except QuotaExceededError as exc:
            raise GroqProviderError(
                status_code=429,
                message=exc.message,
                retry_after=exc.retry_after,
                error_code="quota_exceeded",
            ) from exc

        cfg = self.retry_config
        client = self._build_client(timeout=timeout, user_id=user_id)

        async with client:
            for attempt in range(cfg.max_retries + 1):
                try:
                    response = await invoke_fn(client)
                    self.quota_tracker.record_success(
                        user_id=user_id,
                        total_tokens=_extract_total_tokens(response),
                    )
                    return response
                except Exception as exc:
                    provider_err, retryable, retry_after_header = self._map_and_classify_error(
                        exc,
                        model=model,
                        context=context,
                        key_source=key_source,
                    )
                    if retryable and attempt < cfg.max_retries:
                        delay = compute_backoff_delay(
                            attempt=attempt,
                            cfg=cfg,
                            retry_after_header=retry_after_header,
                        )
                        logger.warning(
                            "Retrying Groq %s for model %s after %.2fs (attempt %s/%s, status=%s)",
                            context,
                            model,
                            delay,
                            attempt + 1,
                            cfg.max_retries,
                            provider_err.status_code,
                        )
                        await asyncio.sleep(delay)
                        continue

                    self.quota_tracker.record_error(
                        user_id=user_id,
                        is_rate_limit=(provider_err.status_code == 429),
                    )
                    raise provider_err

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = 0.2,
        max_completion_tokens: int = 256,
        timeout: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        reasoning_format: Optional[str] = None,
        include_reasoning: Optional[bool] = None,
        user_id: Optional[str] = None,
    ) -> Any:
        """
        Execute a chat completion request against Groq's hosted API with timeout,
        bounded retries, quota checks, and sanitized error handling.
        """
        selected_model = model or self.fast_model

        kwargs: Dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if reasoning_format is not None:
            kwargs["reasoning_format"] = reasoning_format
        if include_reasoning is not None:
            kwargs["include_reasoning"] = include_reasoning

        return await self._execute_with_reliability(
            invoke_fn=lambda client: client.chat.completions.create(**kwargs),
            model=selected_model,
            context="chat",
            user_id=user_id,
            timeout=timeout,
        )

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str,
        content_type: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        timeout: Optional[float] = None,
        user_id: Optional[str] = None,
    ) -> Any:
        """
        Transcribe uploaded audio bytes via Groq Whisper without storing raw audio
        or calling translation endpoints (preserves original language/wording).
        """
        selected_model = model or self.stt_model

        file_tuple = (
            (filename, audio_bytes, content_type)
            if content_type
            else (filename, audio_bytes)
        )
        kwargs: Dict[str, Any] = {
            "model": selected_model,
            "file": file_tuple,
            "response_format": "verbose_json",
            "temperature": 0.0,
        }
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["prompt"] = prompt

        return await self._execute_with_reliability(
            invoke_fn=lambda client: client.audio.transcriptions.create(**kwargs),
            model=selected_model,
            context="stt",
            user_id=user_id,
            timeout=timeout,
        )

    async def test_connection(self, target: str = "fast") -> Dict[str, Any]:
        """
        Verify live Groq connectivity using either the configured fast or primary model.
        """
        model = self.primary_model if target == "primary" else self.fast_model
        started = time.perf_counter()
        response = await self.chat_completion(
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
            model=model,
            temperature=0.0,
            max_completion_tokens=128,
            reasoning_effort="low",
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        message_content = ""
        if getattr(response, "choices", None):
            msg = response.choices[0].message
            message_content = (getattr(msg, "content", None) or "").strip()

        if not message_content:
            raise GroqProviderError(
                status_code=502,
                message="AI provider returned an empty response.",
            )

        usage_obj = getattr(response, "usage", None)
        usage: Dict[str, int] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }

        logger.info(
            "Groq connectivity check succeeded (target=%s, model=%s, latency_ms=%s)",
            target,
            model,
            latency_ms,
        )

        return {
            "connected": True,
            "provider": "groq",
            "target": target,
            "model": getattr(response, "model", model) or model,
            "reply": message_content,
            "latency_ms": latency_ms,
            "usage": usage,
        }


groq_service = GroqService()
