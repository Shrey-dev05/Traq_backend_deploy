import uuid
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from sqlalchemy import String, Integer, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base

class ProductivityProfile(Base):
    __tablename__ = "productivity_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True, nullable=False)
    
    # Chronotype & Energy Windows
    chronotype: Mapped[str] = mapped_column(String(32), default="morning_lark", nullable=False) # morning_lark, night_owl, biphasic, steady
    energy_peak_start: Mapped[str] = mapped_column(String(5), default="09:00", nullable=False)
    energy_peak_end: Mapped[str] = mapped_column(String(5), default="12:00", nullable=False)
    focus_windows_json: Mapped[Optional[str]] = mapped_column(Text, default="[]", nullable=True)
    afternoon_dip_start: Mapped[str] = mapped_column(String(5), default="14:00", nullable=False)
    afternoon_dip_end: Mapped[str] = mapped_column(String(5), default="16:00", nullable=False)

    # Duration Estimation Calibration
    estimation_bias_ratio: Mapped[float] = mapped_column(Float, default=1.0, nullable=False) # actual / estimated (>1 means underestimates)
    deep_work_bias_ratio: Mapped[float] = mapped_column(Float, default=1.2, nullable=False)
    shallow_work_bias_ratio: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)

    # Activity Metrics
    tasks_completed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tasks_postponed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_minutes_logged: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Aggregated heatmap: { "hour_0_23": count_completed }
    hourly_completion_heatmap_json: Mapped[Optional[str]] = mapped_column(Text, default="{}", nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="productivity_profile")

    @property
    def heatmap(self) -> Dict[str, int]:
        try:
            return json.loads(self.hourly_completion_heatmap_json or "{}")
        except Exception:
            return {}

    @heatmap.setter
    def heatmap(self, value: Dict[str, int]):
        self.hourly_completion_heatmap_json = json.dumps(value or {})

    @property
    def focus_windows(self) -> List[Dict[str, str]]:
        try:
            raw = json.loads(self.focus_windows_json or "[]")
            cleaned: List[Dict[str, str]] = []
            if isinstance(raw, list):
                for idx, entry in enumerate(raw):
                    if isinstance(entry, dict) and entry.get("start") and entry.get("end"):
                        cleaned.append(
                            {
                                "start": str(entry["start"])[:5],
                                "end": str(entry["end"])[:5],
                                "label": str(entry.get("label") or f"Focus Block {idx + 1}"),
                            }
                        )
            if cleaned:
                return cleaned
        except Exception:
            pass
        return [
            {
                "start": self.energy_peak_start or "09:00",
                "end": self.energy_peak_end or "12:00",
                "label": "Focus Block 1",
            }
        ]

    @focus_windows.setter
    def focus_windows(self, value: List[Dict[str, str]]):
        self.focus_windows_json = json.dumps(value or [])
