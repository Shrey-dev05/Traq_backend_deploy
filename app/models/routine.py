import uuid
from sqlalchemy import String, Boolean, Integer, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class RoutineItem(Base):
    __tablename__ = "routine_items"
    __table_args__ = (
        Index("ix_routine_items_user_day", "user_id", "day_of_week"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=True) # 0=Sunday, 1=Monday... None=Every day
    start_time: Mapped[str] = mapped_column(String(8), nullable=False) # "HH:MM"
    end_time: Mapped[str] = mapped_column(String(8), nullable=False)   # "HH:MM"
    flexibility: Mapped[str] = mapped_column(String(32), default="FIXED", nullable=False) # FIXED, FLEXIBLE_WINDOW, APPROXIMATE
    is_protected: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
