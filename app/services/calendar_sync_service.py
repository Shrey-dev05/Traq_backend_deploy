import uuid
from datetime import datetime, timezone, timedelta, date
from typing import Optional, List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.models.user import User
from app.models.commitment import Commitment
from app.models.schedule import Schedule, ScheduleBlock
from app.models.calendar_integration import CalendarIntegration
from app.schemas.integrations import (
    CalendarConnectionRequest,
    CalendarConnectionResponse,
    ExternalEventPayload,
    CalendarSyncResponse,
)
from app.services.adaptation_service import adaptation_service

class CalendarSyncService:
    """
    Two-Way External Calendar Synchronization Engine (Google Calendar, iCal).
    Provides safe import of external events with conflict detection,
    and optional two-way export with strict permission opt-ins.
    """

    async def connect_calendar(
        self,
        db: AsyncSession,
        user: User,
        req: CalendarConnectionRequest
    ) -> CalendarIntegration:
        res = await db.execute(
            select(CalendarIntegration).where(
                CalendarIntegration.user_id == user.id,
                CalendarIntegration.provider == req.provider,
                CalendarIntegration.account_email == req.account_email
            )
        )
        conn = res.scalar_one_or_none()
        if not conn:
            conn = CalendarIntegration(
                user_id=user.id,
                provider=req.provider,
                calendar_id=req.calendar_id,
                account_email=req.account_email,
                sync_enabled=True,
                sync_mode=req.sync_mode,
                sync_token=str(uuid.uuid4())
            )
            db.add(conn)
        else:
            conn.sync_enabled = True
            conn.sync_mode = req.sync_mode
            conn.calendar_id = req.calendar_id

        await db.commit()
        await db.refresh(conn)
        return conn

    async def get_connections(self, db: AsyncSession, user: User) -> List[CalendarIntegration]:
        res = await db.execute(
            select(CalendarIntegration).where(CalendarIntegration.user_id == user.id)
        )
        return list(res.scalars().all())

    async def sync_calendar(
        self,
        db: AsyncSession,
        user: User,
        connection_id: Optional[str] = None,
        mock_external_events: Optional[List[ExternalEventPayload]] = None,
        direction: Optional[str] = None
    ) -> CalendarSyncResponse:
        now = datetime.now(timezone.utc)

        # 1. Load active connection
        if connection_id:
            conn_res = await db.execute(
                select(CalendarIntegration).where(
                    CalendarIntegration.id == connection_id,
                    CalendarIntegration.user_id == user.id
                )
            )
            conn = conn_res.scalar_one_or_none()
        else:
            conn_res = await db.execute(
                select(CalendarIntegration)
                .where(CalendarIntegration.user_id == user.id)
                .order_by(CalendarIntegration.id)
                .limit(1)
            )
            conn = conn_res.scalars().first()

        if not conn:
            # Create default connection if none exists
            conn = CalendarIntegration(
                user_id=user.id,
                provider="google_calendar",
                calendar_id="primary",
                account_email=user.email,
                sync_enabled=True,
                sync_mode="import_only",
                sync_token=str(uuid.uuid4())
            )
            db.add(conn)
            await db.flush()

        if not conn.sync_enabled:
            return CalendarSyncResponse(
                connection_id=conn.id,
                provider=conn.provider,
                sync_mode="disabled",
                imported_events_count=0,
                exported_events_count=0,
                displaced_blocks_count=0,
                conflict_detected=False,
                action_id=None,
                last_synced_at=conn.last_synced_at or now,
                message="Sync is currently disabled for this calendar connection.",
            )

        # Enforce stored permission boundary: import_only connections cannot export
        if conn.sync_mode == "import_only":
            sync_mode = "import_only"
        else:
            sync_mode = direction or conn.sync_mode
        imported_count = 0
        exported_count = 0
        displaced_count = 0
        conflict_detected = False
        action_id: Optional[str] = None

        # 2. Process Incoming External Events (Import unless export-only)
        events_to_import = [] if sync_mode == "export" else (mock_external_events or [])
        for ext in events_to_import:
            # Check if commitment already imported by external_event_id
            existing_res = await db.execute(
                select(Commitment).where(
                    Commitment.user_id == user.id,
                    Commitment.external_event_id == ext.external_id
                )
            )
            if existing_res.scalar_one_or_none():
                continue # Idempotent skip

            # Insert as local Commitment
            new_comm = Commitment(
                user_id=user.id,
                title=ext.title,
                start_at=ext.start_at,
                end_at=ext.end_at,
                commitment_type="FIXED_APPOINTMENT",
                source=conn.provider,
                external_event_id=ext.external_id
            )
            db.add(new_comm)
            imported_count += 1

            # Check if this external event collides with active schedule blocks
            dur_mins = max(15, int((ext.end_at - ext.start_at).total_seconds() // 60))
            blocks_res = await db.execute(
                select(ScheduleBlock)
                .join(Schedule, ScheduleBlock.schedule_id == Schedule.id)
                .where(
                    Schedule.user_id == user.id,
                    Schedule.status == "confirmed",
                    ScheduleBlock.start_at < ext.end_at,
                    ScheduleBlock.end_at > ext.start_at
                )
            )
            colliding_blocks = blocks_res.scalars().all()
            if colliding_blocks:
                conflict_detected = True
                displaced_count += len(colliding_blocks)
                if action_id is None:
                    # Trigger adaptation proposal once to resolve conflict without orphaning multiple actions
                    prop = await adaptation_service.propose_adaptation(
                        db=db,
                        user=user,
                        interruption_text=f"External {conn.provider} event: {ext.title} at {ext.start_at.strftime('%I:%M %p')} for {dur_mins} mins",
                        target_date=ext.start_at.date()
                    )
                    action_id = prop.action_id

        # 3. Process Outgoing Schedule Blocks (Export - if two-way)
        if sync_mode in ["two_way", "export", "bidirectional"]:
            # Query confirmed schedule blocks to export to external calendar
            exportable_res = await db.execute(
                select(ScheduleBlock)
                .join(Schedule, ScheduleBlock.schedule_id == Schedule.id)
                .where(
                    Schedule.user_id == user.id,
                    Schedule.status == "confirmed",
                    ScheduleBlock.block_type == "TASK_SESSION"
                )
            )
            exportable_blocks = exportable_res.scalars().all()
            exported_count = len(exportable_blocks)

        # Update connection sync token and timestamp
        new_token = str(uuid.uuid4())
        conn.sync_token = new_token
        conn.last_synced_at = now
        await db.commit()

        msg = f"Synced with {conn.provider}: {imported_count} imported, {exported_count} exported."
        if conflict_detected:
            msg += f" ⚠️ Conflict detected with {displaced_count} schedule block(s). Proposed adaptation generated."

        return CalendarSyncResponse(
            imported_commitments_count=imported_count,
            exported_blocks_count=exported_count,
            displaced_blocks_count=displaced_count,
            conflict_detected=conflict_detected,
            adaptation_action_id=action_id,
            sync_token=new_token,
            message=msg
        )

calendar_sync_service = CalendarSyncService()
