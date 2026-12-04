import uuid
from sqlalchemy import String, Integer, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class BufferSlot(Base):
    __tablename__ = "buffer_slots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False) # 0=Sunday ... 6=Saturday
    start_time: Mapped[str] = mapped_column(String(8), nullable=False) # "HH:MM"
    duration_minutes: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    allocated_minutes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
