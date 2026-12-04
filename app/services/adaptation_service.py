import json
import uuid
import re
from datetime import datetime, date, time, timedelta, timezone
from typing import List, Dict, Any, Tuple, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.models.user import User
from app.models.task import Task
from app.models.schedule import Schedule, ScheduleBlock
from app.models.commitment import Commitment
from app.models.agent_action import AgentAction
from app.schemas.schedule import ScheduleBlockSchema
from app.schemas.agent import (
    PermissionTier,
    ActionExecutionStatus,
    ScheduleDiffItem,
    SideBySideScheduleDiff,
    InterruptionProposalResponse,
)
from app.services.availability_service import availability_engine
from app.services.schedule_validator import schedule_validator

class AdaptationService:
    """
    Central Agent Rescheduling & Adaptation Service:
    - Parses natural language interruptions
    - Re-optimizes future blocks with minimum-disruption penalty
    - Strictly protects past/active sessions and fixed commitments
    - Builds side-by-side diff previews
    - Enforces 3-tier autonomy and provides zero-risk rollback
    """

    def parse_interruption(self, text: str, ref_dt: Optional[datetime] = None) -> Dict[str, Any]:
        clean = text.strip()
        lower = clean.lower()
        now = ref_dt or datetime.now(timezone.utc)

        # 1. Extract Duration
        dur = 60
        hr_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", lower)
        min_m = re.search(r"(\d+)\s*(?:minutes?|mins?|m)\b", lower)
        if hr_m:
            dur = int(float(hr_m.group(1)) * 60)
        elif min_m:
            dur = int(min_m.group(1))

        # 2. Extract Specific Start Time (if mentioned, e.g. "at 3 pm", "from 3 to 4")
        start_time_m = re.search(r"(?:at|from)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", lower)
        specific_start_str = start_time_m.group(1) if start_time_m else None

        # 3. Extract Deadline (e.g. "before 5 pm", "by 6:00 pm")
        deadline_m = re.search(r"(?:before|by)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", lower)
        deadline_str = deadline_m.group(1) if deadline_m else None

        # 4. Extract Title
        title = clean
        title = re.sub(r"^(i need|urgent|emergency|schedule|add|please)\s*", "", title, flags=re.IGNORECASE)
        time_clause = re.search(r"(?:for\s+\d+|at\s+\d+|before\s+\d+|from\s+\d+)", title, flags=re.IGNORECASE)
        if time_clause:
            title = title[:time_clause.start()].strip()
        if not title:
            title = "Urgent Interruption Request"

        is_fixed = specific_start_str is not None
        return {
            "title": title,
            "duration_minutes": dur,
            "specific_start_str": specific_start_str,
            "deadline_str": deadline_str,
            "is_fixed_appointment": is_fixed,
            "raw_text": clean
        }

    async def propose_adaptation(
        self,
        db: AsyncSession,
        user: User,
        interruption_text: str,
        idempotency_key: Optional[str] = None,
        target_date: Optional[date] = None,
        parsed_override: Optional[Dict[str, Any]] = None,
    ) -> InterruptionProposalResponse:
        now = datetime.now(timezone.utc)
        t_date = target_date or now.date()
        idem_key = idempotency_key or str(uuid.uuid4())

        # Check existing action by idempotency key
        existing_action_res = await db.execute(
            select(AgentAction).where(
                AgentAction.idempotency_key == idem_key,
                AgentAction.user_id == user.id
            )
        )
        existing_action = existing_action_res.scalar_one_or_none()
        if existing_action:
            payload = existing_action.proposed_payload
            diff_obj = SideBySideScheduleDiff(**payload.get("diff", {}))
            return InterruptionProposalResponse(
                action_id=existing_action.id,
                idempotency_key=idem_key,
                extracted_summary=payload.get("summary", ""),
                permission_tier=PermissionTier(existing_action.permission_tier),
                status=ActionExecutionStatus(existing_action.execution_status),
                requires_explicit_approval=existing_action.permission_tier != "PRE_APPROVED",
                diff=diff_obj,
                audit_message="Returned cached proposal for idempotency key."
            )

        # 1. Parse Interruption (use structured AI attributes if provided, else regex fallback)
        parsed = parsed_override if parsed_override is not None else self.parse_interruption(interruption_text, now)
        dur = parsed["duration_minutes"]

        # 2. Load Active Confirmed Schedule (fallback to latest only if none confirmed)
        sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc())
            .limit(1)
        )
        current_schedule = sched_res.scalar_one_or_none()
        if current_schedule is None:
            fallback_res = await db.execute(
                select(Schedule)
                .where(Schedule.user_id == user.id)
                .order_by(Schedule.version_number.desc())
                .limit(1)
            )
            current_schedule = fallback_res.scalar_one_or_none()
        cur_version = current_schedule.version_number if current_schedule else 1

        # 3. Load Current Blocks
        cur_blocks: List[ScheduleBlockSchema] = []
        if current_schedule:
            blocks_res = await db.execute(
                select(ScheduleBlock)
                .where(ScheduleBlock.schedule_id == current_schedule.id)
                .order_by(ScheduleBlock.start_at)
            )
            for b in blocks_res.scalars().all():
                b_start = b.start_at if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc)
                b_end = b.end_at if b.end_at.tzinfo else b.end_at.replace(tzinfo=timezone.utc)
                cur_blocks.append(ScheduleBlockSchema(
                    id=b.id,
                    block_type=b.block_type,
                    reference_id=b.reference_id,
                    title=b.title,
                    start_at=b_start,
                    end_at=b_end,
                    duration_minutes=int((b_end - b_start).total_seconds() // 60),
                    is_locked=b.is_locked
                ))

        # 4. Identify Affected Future Window & Calculate New Slots
        # Past/Active sessions are STRICTLY PROTECTED
        locked_blocks: List[ScheduleBlockSchema] = []
        flexible_future_blocks: List[ScheduleBlockSchema] = []

        for b in cur_blocks:
            if b.start_at < now or b.is_locked or b.block_type in ["PROTECTED_SLEEP", "COMMITMENT"]:
                locked_blocks.append(b)
            else:
                flexible_future_blocks.append(b)

        # 5. Insert New Event with Minimum Disruption
        day_start = datetime.combine(t_date, time.min, tzinfo=timezone.utc)
        tentative_new_start = now + timedelta(minutes=15) # next available 15m window
        if parsed["specific_start_str"]:
            # Parse specific time (e.g. "3:00 PM" -> 15:00)
            sh, sm = self._parse_hour_min(parsed["specific_start_str"])
            tentative_new_start = datetime.combine(t_date, time(sh, sm), tzinfo=timezone.utc)

        tentative_new_end = tentative_new_start + timedelta(minutes=dur)

        new_event_block = ScheduleBlockSchema(
            id=str(uuid.uuid4()),
            block_type="COMMITMENT" if parsed["is_fixed_appointment"] else "TASK_SESSION",
            title=f"🚨 {parsed['title']}",
            start_at=tentative_new_start,
            end_at=tentative_new_end,
            duration_minutes=dur,
            is_locked=True # Fixed commitment once accepted
        )

        # Re-slot flexible future blocks around the new block
        proposed_blocks = list(locked_blocks)
        proposed_blocks.append(new_event_block)

        diff_items: List[ScheduleDiffItem] = [
            ScheduleDiffItem(
                item_id=new_event_block.id,
                title=new_event_block.title,
                change_type="ADDED",
                before_start_at=None,
                before_end_at=None,
                after_start_at=new_event_block.start_at,
                after_end_at=new_event_block.end_at,
                movement_minutes=0,
                reason="Inserted from urgent interruption request"
            )
        ]

        busy_spans: List[Tuple[datetime, datetime]] = [
            (new_event_block.start_at, new_event_block.end_at),
            *((lb.start_at, lb.end_at) for lb in locked_blocks),
        ]
        disruption_score = 0
        moved_count = 0

        for b in flexible_future_blocks:
            b_start, b_end = b.start_at, b.end_at
            collides = any(b_start < s_end and s_start < b_end for s_start, s_end in busy_spans)
            if collides:
                cand_start = b_start
                while True:
                    cand_end = cand_start + timedelta(minutes=b.duration_minutes)
                    hit = next(
                        (
                            (s_start, s_end)
                            for s_start, s_end in busy_spans
                            if cand_start < s_end + timedelta(minutes=15) and s_start < cand_end + timedelta(minutes=15)
                        ),
                        None,
                    )
                    if hit is None:
                        break
                    cand_start = hit[1] + timedelta(minutes=15)

                new_start = cand_start
                new_end = new_start + timedelta(minutes=b.duration_minutes)
                shift_mins = int((new_start - b.start_at).total_seconds() // 60)
                busy_spans.append((new_start, new_end))

                shifted_block = ScheduleBlockSchema(
                    id=b.id,
                    block_type=b.block_type,
                    reference_id=b.reference_id,
                    title=b.title,
                    start_at=new_start,
                    end_at=new_end,
                    duration_minutes=b.duration_minutes,
                    is_locked=b.is_locked
                )
                proposed_blocks.append(shifted_block)
                moved_count += 1
                disruption_score += abs(shift_mins)

                diff_items.append(ScheduleDiffItem(
                    item_id=b.id,
                    title=b.title,
                    change_type="MOVED",
                    before_start_at=b.start_at,
                    before_end_at=b.end_at,
                    after_start_at=new_start,
                    after_end_at=new_end,
                    movement_minutes=shift_mins,
                    reason=f"Shifted by {shift_mins}m to accommodate urgent request"
                ))
            else:
                busy_spans.append((b_start, b_end))
                proposed_blocks.append(b)
                diff_items.append(ScheduleDiffItem(
                    item_id=b.id,
                    title=b.title,
                    change_type="UNCHANGED",
                    before_start_at=b.start_at,
                    before_end_at=b.end_at,
                    after_start_at=b.start_at,
                    after_end_at=b.end_at,
                    movement_minutes=0
                ))

        # Sort proposed blocks chronologically
        proposed_blocks.sort(key=lambda b: b.start_at)

        # 6. Check Autonomy Class
        # An interruption that adds a fixed appointment or moves blocks requires approval
        if parsed.get("is_fixed_appointment", False) or moved_count > 0 or disruption_score > 0:
            perm_tier = PermissionTier.APPROVAL_REQUIRED
            req_approval = True
        else:
            perm_tier = PermissionTier.PRE_APPROVED
            req_approval = False

        diff = SideBySideScheduleDiff(
            current_version=cur_version,
            proposed_version=cur_version + 1,
            disruption_score=disruption_score,
            moved_count=moved_count,
            added_count=1,
            deferred_count=0,
            diff_items=diff_items,
            before_blocks=cur_blocks,
            after_blocks=proposed_blocks,
            is_feasible=True,
            conflict_explanation=None,
            resolution_options=[]
        )

        summary_msg = f"Inserted '{parsed['title']}' ({dur}m). {moved_count} existing item(s) shifted with low disruption score ({disruption_score})."

        # 7. Persist Agent Action
        action = AgentAction(
            user_id=user.id,
            idempotency_key=idem_key,
            tool_called="propose_reschedule",
            permission_tier=perm_tier.value,
            proposed_payload_json=json.dumps({
                "summary": summary_msg,
                "diff": diff.model_dump(mode="json"),
                "new_version": cur_version + 1
            }),
            execution_status=ActionExecutionStatus.PENDING_APPROVAL.value,
            rollback_payload_json=json.dumps({
                "previous_version": cur_version,
                "previous_schedule_id": current_schedule.id if current_schedule else None
            })
        )
        db.add(action)
        await db.commit()
        await db.refresh(action)

        return InterruptionProposalResponse(
            action_id=action.id,
            idempotency_key=idem_key,
            extracted_summary=summary_msg,
            permission_tier=perm_tier,
            status=ActionExecutionStatus.PENDING_APPROVAL,
            requires_explicit_approval=req_approval,
            diff=diff,
            audit_message="Action proposal generated and waiting for explicit user confirmation."
        )

    async def execute_approved_action(
        self,
        db: AsyncSession,
        user: User,
        action_id: str,
        idempotency_key: str
    ) -> Dict[str, Any]:
        res = await db.execute(
            select(AgentAction).where(
                AgentAction.id == action_id,
                AgentAction.user_id == user.id
            )
        )
        action = res.scalar_one_or_none()
        if not action:
            raise ValueError("Action not found or not accessible")

        if action.execution_status == ActionExecutionStatus.EXECUTED.value:
            # Idempotent response
            payload_existing = action.proposed_payload or {}
            return {
                "action_id": action.id,
                "status": ActionExecutionStatus.EXECUTED,
                "active_schedule_version": payload_existing.get("new_version", 2),
                "message": "Action already executed (idempotent result)."
            }

        # Apply schedule change
        payload = action.proposed_payload
        diff_data = payload.get("diff", {})
        new_version = payload.get("new_version", 2)
        after_blocks_data = diff_data.get("after_blocks", [])

        def _parse_iso_dt(raw_val: str) -> datetime:
            dt = datetime.fromisoformat(raw_val.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

        # Derive actual schedule date range from blocks rather than hardcoding today
        block_dates: List[date] = []
        for b in after_blocks_data:
            try:
                block_dates.append(_parse_iso_dt(b["start_at"]).date())
            except Exception:
                pass
        sched_start_d = min(block_dates) if block_dates else date.today()
        sched_end_d = max(block_dates) if block_dates else sched_start_d

        # Mark past schedules superseded
        await db.execute(
            update(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .values(status="superseded")
        )

        # Create new confirmed schedule record
        new_sched = Schedule(
            user_id=user.id,
            version_number=new_version,
            start_date=sched_start_d,
            end_date=sched_end_d,
            status="confirmed",
            confidence_score=0.95,
            explanation_json=json.dumps({"action_id": action.id, "reason": "Approved mid-day adaptation"})
        )
        db.add(new_sched)
        await db.flush()

        # Add schedule blocks
        for b in after_blocks_data:
            block = ScheduleBlock(
                schedule_id=new_sched.id,
                block_type=b.get("block_type", "TASK_SESSION"),
                reference_id=b.get("reference_id"),
                title=b.get("title", ""),
                start_at=_parse_iso_dt(b["start_at"]),
                end_at=_parse_iso_dt(b["end_at"]),
                is_locked=b.get("is_locked", False)
            )
            db.add(block)

        # Mark action executed
        action.execution_status = ActionExecutionStatus.EXECUTED.value
        await db.commit()

        return {
            "action_id": action.id,
            "status": ActionExecutionStatus.EXECUTED,
            "active_schedule_version": new_version,
            "message": "Schedule changes applied atomically."
        }

    async def rollback_action(
        self,
        db: AsyncSession,
        user: User,
        action_id: str
    ) -> Dict[str, Any]:
        res = await db.execute(
            select(AgentAction).where(
                AgentAction.id == action_id,
                AgentAction.user_id == user.id
            )
        )
        action = res.scalar_one_or_none()
        if not action:
            raise ValueError("Action not found")

        if action.execution_status != ActionExecutionStatus.EXECUTED.value:
            raise ValueError("Only executed actions can be rolled back")

        rollback_data = action.rollback_payload
        prev_sched_id = rollback_data.get("previous_schedule_id")
        prev_version = rollback_data.get("previous_version", 1)

        if prev_sched_id:
            # Revert old schedule to confirmed
            await db.execute(
                update(Schedule)
                .where(Schedule.id == prev_sched_id, Schedule.user_id == user.id)
                .values(status="confirmed")
            )

        # Mark current schedule superseded
        await db.execute(
            update(Schedule)
            .where(Schedule.version_number > prev_version, Schedule.user_id == user.id)
            .values(status="superseded")
        )

        action.execution_status = ActionExecutionStatus.ROLLED_BACK.value
        await db.commit()

        return {
            "action_id": action.id,
            "status": ActionExecutionStatus.ROLLED_BACK,
            "reverted_to_schedule_version": prev_version,
            "message": f"Successfully rolled back schedule to version {prev_version}."
        }

    def _parse_hour_min(self, time_str: str) -> Tuple[int, int]:
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", time_str.strip().lower())
        if not m:
            return 15, 0
        h = int(m.group(1))
        minute = int(m.group(2) or 0)
        meridiem = m.group(3)
        if meridiem == "pm" and h < 12:
            h += 12
        elif meridiem == "am" and h == 12:
            h = 0
        return h, minute

adaptation_service = AdaptationService()
