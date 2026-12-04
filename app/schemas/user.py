from datetime import datetime
import re
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


_HHMM_CLOCK_RE = re.compile(r"^\s*(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:AM|PM))?\s*$|^\s*(?:1[0-2]|0?[1-9]):[0-5]\d\s*(?:AM|PM)\s*$", re.IGNORECASE)
_VALID_AUTONOMY_TIERS = Literal[
    "MANUAL_ONLY",
    "SUGGEST_ONLY",
    "APPROVAL_REQUIRED",
    "AUTO_EXECUTE",
    "AUTONOMOUS",
]


class UserPreferenceBase(BaseModel):
    default_sleep_start: str = "23:00"
    default_sleep_end: str = "07:00"
    max_daily_focus_minutes: int = 360
    min_break_between_tasks: int = 15
    autonomy_tier: str = "APPROVAL_REQUIRED"
    sunday_recovery_enabled: bool = True

class UserPreferenceResponse(UserPreferenceBase):
    id: str
    user_id: str
    has_custom_groq_key: bool = False
    groq_api_key_masked: Optional[str] = None
    model_config = ConfigDict(from_attributes=True)

class UserPreferenceUpdate(BaseModel):
    default_sleep_start: Optional[str] = None
    default_sleep_end: Optional[str] = None
    max_daily_focus_minutes: Optional[int] = Field(default=None, ge=15, le=1440)
    min_break_between_tasks: Optional[int] = Field(default=None, ge=0, le=120)
    autonomy_tier: Optional[_VALID_AUTONOMY_TIERS] = None
    sunday_recovery_enabled: Optional[bool] = None
    groq_api_key: Optional[str] = None

    @field_validator("default_sleep_start", "default_sleep_end")
    @classmethod
    def validate_clock_str(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned or not _HHMM_CLOCK_RE.match(cleaned):
            raise ValueError("Time must be in valid HH:MM or HH:MM AM/PM format.")
        return cleaned

class UserResponse(BaseModel):
    id: str
    email: EmailStr
    full_name: Optional[str] = None
    timezone: str
    locale: str
    created_at: datetime
    preferences: Optional[UserPreferenceResponse] = None
    model_config = ConfigDict(from_attributes=True)
