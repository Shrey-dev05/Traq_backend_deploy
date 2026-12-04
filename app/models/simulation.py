from datetime import date, datetime, timezone
from typing import Optional
import uuid

from sqlalchemy import Date, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class SimulationRun(Base):
    """Durable What-If sandbox snapshot so previews survive backend restarts/sleep."""

    __tablename__ = "simulation_runs"
    __table_args__ = (
        Index("ix_simulation_runs_user_expires", "user_id", "expires_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    scenario_text: Mapped[str] = mapped_column(Text, nullable=False)
    feasibility: Mapped[str] = mapped_column(String(32), nullable=False)
    after_blocks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    cur_schedule_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    cur_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
