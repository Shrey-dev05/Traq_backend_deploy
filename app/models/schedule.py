import uuid
import json
from datetime import datetime, date, timezone
from typing import List, Optional
from sqlalchemy import String, Boolean, Integer, Float, DateTime, Date, ForeignKey, Text, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base

class Schedule(Base):
    __tablename__ = "schedules"
    __table_args__ = (
        Index("ix_schedules_user_status_created", "user_id", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="proposed", nullable=False) # proposed, confirmed, superseded, rejected
    solver_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    explanation_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    blocks: Mapped[List["ScheduleBlock"]] = relationship("ScheduleBlock", back_populates="schedule", cascade="all, delete-orphan")

    @property
    def explanation(self) -> dict:
        try:
            return json.loads(self.explanation_json or "{}")
        except Exception:
            return {}

    @explanation.setter
    def explanation(self, value: dict):
        self.explanation_json = json.dumps(value or {})

class ScheduleBlock(Base):
    __tablename__ = "schedule_blocks"
    __table_args__ = (
        Index("ix_schedule_blocks_sched_start", "schedule_id", "start_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    schedule_id: Mapped[str] = mapped_column(String(36), ForeignKey("schedules.id", ondelete="CASCADE"), index=True, nullable=False)
    block_type: Mapped[str] = mapped_column(String(32), nullable=False) # TASK_SESSION, COMMITMENT, ROUTINE, BUFFER, PROTECTED_SLEEP
    reference_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    is_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    schedule: Mapped["Schedule"] = relationship("Schedule", back_populates="blocks")
