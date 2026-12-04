import uuid
import json
from datetime import datetime, timezone
from sqlalchemy import String, DateTime, ForeignKey, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.db.base import Base

class AgentAction(Base):
    __tablename__ = "agent_actions"
    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_agent_actions_user_idempotency"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    tool_called: Mapped[str] = mapped_column(String(64), nullable=False)
    permission_tier: Mapped[str] = mapped_column(String(32), default="APPROVAL_REQUIRED", nullable=False)
    proposed_payload_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    execution_status: Mapped[str] = mapped_column(String(32), default="pending_approval", nullable=False)
    rollback_payload_json: Mapped[str] = mapped_column(Text, default="{}", nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    @property
    def proposed_payload(self) -> dict:
        try:
            return json.loads(self.proposed_payload_json or "{}")
        except Exception:
            return {}

    @proposed_payload.setter
    def proposed_payload(self, value: dict):
        self.proposed_payload_json = json.dumps(value or {})

    @property
    def rollback_payload(self) -> dict:
        try:
            return json.loads(self.rollback_payload_json or "{}")
        except Exception:
            return {}

    @rollback_payload.setter
    def rollback_payload(self, value: dict):
        self.rollback_payload_json = json.dumps(value or {})
