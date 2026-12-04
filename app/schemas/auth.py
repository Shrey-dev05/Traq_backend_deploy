from typing import Optional
from zoneinfo import available_timezones
from pydantic import BaseModel, EmailStr, Field, field_validator


_VALID_TIMEZONES = available_timezones() | {"UTC"}


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=72)
    full_name: Optional[str] = Field(default=None, max_length=120)
    timezone: str = Field(default="Asia/Kolkata", max_length=64)

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password cannot exceed 72 UTF-8 bytes.")
        return v

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if cleaned not in _VALID_TIMEZONES:
            raise ValueError(f"Unknown IANA timezone: {v}")
        return cleaned

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    expires_in: int

class TokenPayload(BaseModel):
    sub: Optional[str] = None
    exp: Optional[int] = None
