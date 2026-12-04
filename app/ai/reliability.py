from dataclasses import dataclass
from datetime import date, datetime, timezone
import random
from typing import Dict, Optional

from app.core.config import settings


@dataclass
class RetryConfig:
    max_retries: int = 2
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 4.0

    @classmethod
    def from_settings(cls) -> "RetryConfig":
        return cls(
            max_retries=max(0, min(int(settings.GROQ_MAX_RETRIES), 5)),
            base_delay_seconds=max(0.01, float(settings.GROQ_RETRY_BASE_DELAY_SECONDS)),
            max_delay_seconds=max(0.05, float(settings.GROQ_RETRY_MAX_DELAY_SECONDS)),
        )


def compute_backoff_delay(
    attempt: int,
    cfg: RetryConfig,
    retry_after_header: Optional[str] = None,
) -> float:
    """
    Compute bounded exponential backoff with full jitter, honoring Retry-After
    when present and bounded within cfg.max_delay_seconds.
    """
    if retry_after_header is not None:
        try:
            ra_seconds = float(str(retry_after_header).strip())
            if ra_seconds >= 0:
                return round(min(ra_seconds, cfg.max_delay_seconds), 4)
        except ValueError:
            pass

    exp_cap = min(cfg.max_delay_seconds, cfg.base_delay_seconds * (2 ** attempt))
    jittered = random.uniform(exp_cap * 0.5, exp_cap)
    return round(jittered, 4)


class QuotaExceededError(Exception):
    """Raised when per-user or organization-wide AI usage limits are exceeded."""

    def __init__(self, message: str, retry_after: str = "60"):
        super().__init__(message)
        self.status_code = 429
        self.message = message
        self.retry_after = retry_after


class AIQuotaTracker:
    """
    Tracks per-user daily AI requests and organization-level daily token consumption.
    Resets cleanly on UTC date rollover without persisting sensitive prompt payloads.
    """

    def __init__(
        self,
        user_daily_request_limit: Optional[int] = None,
        org_daily_token_limit: Optional[int] = None,
    ):
        self._user_limit_override = user_daily_request_limit
        self._org_limit_override = org_daily_token_limit
        self._current_day: date = datetime.now(timezone.utc).date()
        self._user_requests: Dict[str, int] = {}
        self._org_tokens_used: int = 0
        self._org_requests: int = 0
        self._rate_limit_hits: int = 0
        self._error_count: int = 0

    @property
    def user_daily_request_limit(self) -> int:
        if self._user_limit_override is not None:
            return self._user_limit_override
        return int(settings.GROQ_USER_DAILY_REQUEST_LIMIT)

    @property
    def org_daily_token_limit(self) -> int:
        if self._org_limit_override is not None:
            return self._org_limit_override
        return int(settings.GROQ_ORG_DAILY_TOKEN_LIMIT)

    def _rollover_if_needed(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._current_day:
            self._current_day = today
            self._user_requests.clear()
            self._org_tokens_used = 0
            self._org_requests = 0
            self._rate_limit_hits = 0
            self._error_count = 0

    def reset(self) -> None:
        self._current_day = datetime.now(timezone.utc).date()
        self._user_requests.clear()
        self._org_tokens_used = 0
        self._org_requests = 0
        self._rate_limit_hits = 0
        self._error_count = 0

    def check_quota(self, user_id: Optional[str] = None, skip_org_quota: bool = False) -> None:
        self._rollover_if_needed()
        if not skip_org_quota and self._org_tokens_used >= self.org_daily_token_limit:
            raise QuotaExceededError(
                "Organization AI daily token quota reached. Please try again later."
            )
        if user_id:
            used = self._user_requests.get(user_id, 0)
            if used >= self.user_daily_request_limit:
                raise QuotaExceededError(
                    "Daily AI request limit reached for this account. Please try again tomorrow."
                )

    def record_success(self, user_id: Optional[str] = None, total_tokens: int = 0) -> None:
        self._rollover_if_needed()
        self._org_requests += 1
        self._org_tokens_used += max(0, int(total_tokens))
        if user_id:
            self._user_requests[user_id] = self._user_requests.get(user_id, 0) + 1

    def record_error(self, user_id: Optional[str] = None, is_rate_limit: bool = False) -> None:
        self._rollover_if_needed()
        self._error_count += 1
        if is_rate_limit:
            self._rate_limit_hits += 1
        if user_id:
            self._user_requests[user_id] = self._user_requests.get(user_id, 0) + 1

    def get_usage_summary(self, user_id: Optional[str] = None) -> Dict[str, object]:
        self._rollover_if_needed()
        user_used = self._user_requests.get(user_id, 0) if user_id else 0
        return {
            "date_utc": self._current_day.isoformat(),
            "user_requests_used": user_used,
            "user_daily_request_limit": self.user_daily_request_limit,
            "user_requests_remaining": max(0, self.user_daily_request_limit - user_used),
            "org_requests_today": self._org_requests,
            "org_tokens_used": self._org_tokens_used,
            "org_daily_token_limit": self.org_daily_token_limit,
            "org_tokens_remaining": max(0, self.org_daily_token_limit - self._org_tokens_used),
            "rate_limit_hits": self._rate_limit_hits,
            "provider_errors": self._error_count,
        }


ai_quota_tracker = AIQuotaTracker()
