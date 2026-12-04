import uuid
import json
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from sqlalchemy import String, Boolean, Integer, DateTime, ForeignKey, Text, Index, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base

class Task(Base):
    __tablename__ = "tasks"
    __table_args__ = (
        Index("ix_tasks_user_status_created", "user_id", "status", "created_at"),
        UniqueConstraint("user_id", "idempotency_key", name="uq_tasks_user_idempotency"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    category: Mapped[str] = mapped_column(String(64), default="work", nullable=False)
    priority: Mapped[str] = mapped_column(String(8), default="P3", nullable=False)
    cognitive_load: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    estimated_duration: Mapped[int] = mapped_column(Integer, nullable=False)
    remaining_effort: Mapped[int] = mapped_column(Integer, nullable=False)
    deadline: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    splittable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    min_session_duration: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    preferred_window: Mapped[str] = mapped_column(String(32), default="any", nullable=False)
    dependencies_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    subtasks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="inbox", nullable=False)
    postponement_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions: Mapped[List["TaskSession"]] = relationship("TaskSession", back_populates="task", cascade="all, delete-orphan")

    @property
    def dependencies(self) -> List[str]:
        try:
            return json.loads(self.dependencies_json)
        except Exception:
            return []

    @dependencies.setter
    def dependencies(self, value: List[str]):
        self.dependencies_json = json.dumps(value or [])

    @property
    def subtasks(self) -> List[Dict[str, Any]]:
        try:
            raw = json.loads(self.subtasks_json or "[]")
            if isinstance(raw, list):
                return [
                    {
                        "id": str(item.get("id") or uuid.uuid4()),
                        "title": str(item.get("title") or "").strip(),
                        "is_completed": bool(item.get("is_completed", False)),
                    }
                    for item in raw
                    if isinstance(item, dict) and str(item.get("title") or "").strip()
                ]
        except Exception:
            pass
        return []

    @subtasks.setter
    def subtasks(self, value: List[Dict[str, Any]]):
        cleaned = [
            {
                "id": str(item.get("id") or uuid.uuid4()),
                "title": str(item.get("title") or "").strip()[:255],
                "is_completed": bool(item.get("is_completed", False)),
            }
            for item in (value or [])
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ]
        self.subtasks_json = json.dumps(cleaned)

class TaskSession(Base):
    __tablename__ = "task_sessions"
    __table_args__ = (
        Index("ix_task_sessions_user_task", "user_id", "task_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id: Mapped[str] = mapped_column(String(36), ForeignKey("tasks.id", ondelete="CASCADE"), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    planned_start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    planned_end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    actual_start_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    actual_end_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="scheduled", nullable=False)
    session_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    task: Mapped["Task"] = relationship("Task", back_populates="sessions")
