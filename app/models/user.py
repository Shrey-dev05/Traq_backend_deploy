import uuid
from datetime import datetime, timezone
from sqlalchemy import String, Boolean, Integer, DateTime, ForeignKey, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.security import decrypt_secret, mask_api_key
from app.db.base import Base

from typing import TYPE_CHECKING, Optional
if TYPE_CHECKING:
    from app.models.productivity import ProductivityProfile

class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=True)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata", nullable=False)
    locale: Mapped[str] = mapped_column(String(16), default="en-IN", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    preferences: Mapped["UserPreference"] = relationship("UserPreference", back_populates="user", uselist=False, cascade="all, delete-orphan")
    productivity_profile: Mapped[Optional["ProductivityProfile"]] = relationship("ProductivityProfile", back_populates="user", uselist=False, cascade="all, delete-orphan")

class UserPreference(Base):
    __tablename__ = "user_preferences"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    default_sleep_start: Mapped[str] = mapped_column(String(8), default="23:00", nullable=False)
    default_sleep_end: Mapped[str] = mapped_column(String(8), default="07:00", nullable=False)
    max_daily_focus_minutes: Mapped[int] = mapped_column(Integer, default=360, nullable=False)
    min_break_between_tasks: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    autonomy_tier: Mapped[str] = mapped_column(String(32), default="APPROVAL_REQUIRED", nullable=False)
    sunday_recovery_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    groq_api_key_encrypted: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="preferences")

    @property
    def has_custom_groq_key(self) -> bool:
        return bool(self.groq_api_key_encrypted and decrypt_secret(self.groq_api_key_encrypted))

    @property
    def groq_api_key_masked(self) -> Optional[str]:
        raw = decrypt_secret(self.groq_api_key_encrypted)
        return mask_api_key(raw) if raw else None
