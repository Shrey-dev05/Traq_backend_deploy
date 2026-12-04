import uuid
from sqlalchemy import String, Boolean, Integer, ForeignKey, Text, Index
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class TaskBacklog(Base):
    __tablename__ = "task_backlog"
    __table_args__ = (
        Index("ix_task_backlog_user_arch_carry", "user_id", "is_archived", "carryover_count"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id: Mapped[str] = mapped_column(String(36), ForeignKey("tasks.id", ondelete="CASCADE"), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    origin_week: Mapped[str] = mapped_column(String(16), nullable=False) # e.g. "2026-W48"
    carryover_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_postponed_reason: Mapped[str] = mapped_column(Text, nullable=True)
    eligible_for_sunday: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
