import json
import re
import uuid
from datetime import datetime, date, time, timedelta, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import delete, select, update

from app.models.user import User, UserPreference
from app.models.schedule import Schedule, ScheduleBlock
from app.models.simulation import SimulationRun
from app.scheduling.constraints import _clock_token_to_minutes
from app.schemas.simulation import (
    WhatIfSimulationRequest,
    WhatIfSimulationResponse,
    SimulatedBlockChange,
    WhatIfApplyRequest,
    WhatIfApplyResponse,
)

# In-memory sandbox cache for simulations (Zero DB writes to active schedule)
SIMULATION_TTL_SECONDS = 1800
MAX_SIMULATIONS = 256
SIMULATION_STORE: Dict[str, Dict[str, Any]] = {}


def _prune_simulation_store(now: Optional[datetime] = None) -> None:
    ref = now or datetime.now(timezone.utc)
    expired = [
        sid
        for sid, payload in SIMULATION_STORE.items()
        if (ref - payload.get("created_at", ref)).total_seconds() > SIMULATION_TTL_SECONDS
    ]
    for sid in expired:
        SIMULATION_STORE.pop(sid, None)
    while len(SIMULATION_STORE) >= MAX_SIMULATIONS:
        oldest_sid = next(iter(SIMULATION_STORE), None)
        if not oldest_sid:
            break
        SIMULATION_STORE.pop(oldest_sid, None)

class SimulationService:
    """
    What-If Scheduling Simulation Sandbox Engine.
    Evaluates hypotheticals (e.g. taking afternoon off, adding emergency meetings, late starts)
    in an isolated sandbox with zero side effects on active schedules.
    """

    DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    async def run_what_if_simulation(
        self,
        db: AsyncSession,
        user: User,
        req: WhatIfSimulationRequest
    ) -> WhatIfSimulationResponse:
        now = datetime.now(timezone.utc)
        target_date = req.target_date or self._infer_date_from_prompt(req.scenario_text, now.date())

        # 1. Parse Scenario Window
        block_start, block_end, dur_mins = self._parse_scenario_window(req.scenario_text, target_date, now)
        if req.blocked_window_start and req.blocked_window_end:
            block_start = req.blocked_window_start
            block_end = req.blocked_window_end
            dur_mins = int((block_end - block_start).total_seconds() // 60)

        # 2. Load Active Confirmed Schedule
        sched_res = await db.execute(
            select(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .order_by(Schedule.version_number.desc())
            .limit(1)
        )
        cur_schedule = sched_res.scalar_one_or_none()

        cur_blocks: List[ScheduleBlock] = []
        if cur_schedule:
            b_res = await db.execute(
                select(ScheduleBlock)
                .where(ScheduleBlock.schedule_id == cur_schedule.id)
                .order_by(ScheduleBlock.start_at)
            )
            cur_blocks = list(b_res.scalars().all())

        # 3. Simulate Sandbox Re-slotting
        simulated_changes: List[SimulatedBlockChange] = []
        displaced_tasks: List[str] = []
        simulated_after_blocks: List[Dict[str, Any]] = []

        scenario_item_id = str(uuid.uuid4())
        scenario_title = f"🧪 [Scenario] {req.scenario_text[:60]}"
        simulated_changes.append(SimulatedBlockChange(
            item_id=scenario_item_id,
            title=scenario_title,
            original_start=None,
            original_end=None,
            simulated_start=block_start,
            simulated_end=block_end,
            status="ADDED_SCENARIO",
            delta_minutes=0
        ))
        simulated_after_blocks.append({
            "id": scenario_item_id,
            "title": scenario_title,
            "block_type": "COMMITMENT",
            "start_at": block_start,
            "end_at": block_end,
            "is_locked": True
        })

        # Load user sleep preference (end of day bound)
        pref_res = await db.execute(select(UserPreference).where(UserPreference.user_id == user.id))
        prefs = pref_res.scalar_one_or_none()
        sleep_str = prefs.default_sleep_start if prefs else "23:00"
        sleep_mins = _clock_token_to_minutes(sleep_str)
        if sleep_mins is None:
            sleep_mins = 23 * 60
        sh, sm = divmod(sleep_mins, 60)
        day_cutoff = datetime.combine(target_date, time(sh, sm), tzinfo=timezone.utc)

        busy_spans: List[tuple[datetime, datetime]] = [(block_start, block_end)]
        fixed_blocks: List[ScheduleBlock] = []
        flexible_blocks: List[ScheduleBlock] = []
        for b in cur_blocks:
            b_start = b.start_at if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc)
            b_end = b.end_at if b.end_at.tzinfo else b.end_at.replace(tzinfo=timezone.utc)
            if b.is_locked or b.block_type in ("PROTECTED_SLEEP", "COMMITMENT"):
                fixed_blocks.append(b)
                busy_spans.append((b_start, b_end))
            else:
                flexible_blocks.append(b)

        for b in fixed_blocks:
            b_start = b.start_at if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc)
            b_end = b.end_at if b.end_at.tzinfo else b.end_at.replace(tzinfo=timezone.utc)
            simulated_changes.append(SimulatedBlockChange(
                item_id=b.id,
                title=b.title,
                original_start=b_start,
                original_end=b_end,
                simulated_start=b_start,
                simulated_end=b_end,
                status="UNCHANGED",
                delta_minutes=0
            ))
            simulated_after_blocks.append({
                "id": b.id,
                "reference_id": b.reference_id,
                "title": b.title,
                "block_type": b.block_type,
                "start_at": b_start,
                "end_at": b_end,
                "is_locked": b.is_locked
            })

        disruption_score = 0
        deadline_violations = 0

        for b in flexible_blocks:
            b_start = b.start_at if b.start_at.tzinfo else b.start_at.replace(tzinfo=timezone.utc)
            b_end = b.end_at if b.end_at.tzinfo else b.end_at.replace(tzinfo=timezone.utc)
            b_dur = int((b_end - b_start).total_seconds() // 60)

            collides = any(b_start < s_end and s_start < b_end for s_start, s_end in busy_spans)
            if collides:
                cand_start = max(b_start, block_end + timedelta(minutes=15))
                while True:
                    cand_end = cand_start + timedelta(minutes=b_dur)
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
                new_end = new_start + timedelta(minutes=b_dur)
                shift_delta = int((new_start - b_start).total_seconds() // 60)

                if new_end > day_cutoff:
                    # Past end of day: displaced to backlog
                    displaced_tasks.append(b.title)
                    disruption_score += 120
                    simulated_changes.append(SimulatedBlockChange(
                        item_id=b.id,
                        title=b.title,
                        original_start=b_start,
                        original_end=b_end,
                        simulated_start=None,
                        simulated_end=None,
                        status="DISPLACED_TO_BACKLOG",
                        delta_minutes=shift_delta
                    ))
                else:
                    busy_spans.append((new_start, new_end))
                    disruption_score += abs(shift_delta)
                    simulated_changes.append(SimulatedBlockChange(
                        item_id=b.id,
                        title=b.title,
                        original_start=b_start,
                        original_end=b_end,
                        simulated_start=new_start,
                        simulated_end=new_end,
                        status="SHIFTED",
                        delta_minutes=shift_delta
                    ))
                    simulated_after_blocks.append({
                        "id": b.id,
                        "reference_id": b.reference_id,
                        "title": b.title,
                        "block_type": b.block_type,
                        "start_at": new_start,
                        "end_at": new_end,
                        "is_locked": b.is_locked
                    })
            else:
                busy_spans.append((b_start, b_end))
                simulated_changes.append(SimulatedBlockChange(
                    item_id=b.id,
                    title=b.title,
                    original_start=b_start,
                    original_end=b_end,
                    simulated_start=b_start,
                    simulated_end=b_end,
                    status="UNCHANGED",
                    delta_minutes=0
                ))
                simulated_after_blocks.append({
                    "id": b.id,
                    "reference_id": b.reference_id,
                    "title": b.title,
                    "block_type": b.block_type,
                    "start_at": b_start,
                    "end_at": b_end,
                    "is_locked": b.is_locked
                })

        # Determine Feasibility
        if deadline_violations > 0:
            feasibility = "INFEASIBLE"
            summary = f"Infeasible: Scenario causes {deadline_violations} deadline violation(s)."
        elif len(displaced_tasks) > 0:
            feasibility = "AT_RISK"
            summary = f"At Risk: Scenario displaces {len(displaced_tasks)} task(s) to Persistent Task Memory backlog ({', '.join(displaced_tasks[:2])})."
        else:
            feasibility = "FEASIBLE"
            summary = f"Feasible: All existing sessions fit comfortably with minor schedule shifts (disruption score: {disruption_score})."

        # Persist simulation snapshot durably in PostgreSQL/SQLite (restart-safe) + mirror disposable RAM cache
        await db.execute(
            delete(SimulationRun).where(
                SimulationRun.user_id == user.id,
                SimulationRun.expires_at < now,
            )
        )
        _prune_simulation_store(now)
        sim_id = str(uuid.uuid4())
        expires_at = now + timedelta(seconds=SIMULATION_TTL_SECONDS)
        serialized_blocks = [
            {
                "id": b.get("id"),
                "block_type": b.get("block_type", "TASK_SESSION"),
                "reference_id": b.get("reference_id"),
                "title": b["title"],
                "start_at": b["start_at"].isoformat() if isinstance(b.get("start_at"), datetime) else b.get("start_at"),
                "end_at": b["end_at"].isoformat() if isinstance(b.get("end_at"), datetime) else b.get("end_at"),
                "is_locked": bool(b.get("is_locked", False)),
            }
            for b in simulated_after_blocks
        ]
        db.add(
            SimulationRun(
                id=sim_id,
                user_id=user.id,
                target_date=target_date,
                scenario_text=req.scenario_text,
                feasibility=feasibility,
                after_blocks_json=json.dumps(serialized_blocks),
                cur_schedule_id=cur_schedule.id if cur_schedule else None,
                cur_version=cur_schedule.version_number if cur_schedule else 1,
                created_at=now,
                expires_at=expires_at,
            )
        )
        await db.commit()

        SIMULATION_STORE[sim_id] = {
            "simulation_id": sim_id,
            "user_id": user.id,
            "created_at": now,
            "target_date": target_date,
            "scenario_text": req.scenario_text,
            "feasibility": feasibility,
            "after_blocks": simulated_after_blocks,
            "cur_schedule_id": cur_schedule.id if cur_schedule else None,
            "cur_version": cur_schedule.version_number if cur_schedule else 1
        }

        return WhatIfSimulationResponse(
            simulation_id=sim_id,
            scenario_description=req.scenario_text,
            feasibility=feasibility,
            displaced_task_count=len(displaced_tasks),
            displaced_tasks=displaced_tasks,
            deadline_violations_count=deadline_violations,
            disruption_score=disruption_score,
            simulated_changes=simulated_changes,
            impact_summary=summary,
            can_apply=feasibility != "INFEASIBLE"
        )

    async def apply_simulation(
        self,
        db: AsyncSession,
        user: User,
        req: WhatIfApplyRequest
    ) -> WhatIfApplyResponse:
        now = datetime.now(timezone.utc)
        _prune_simulation_store(now)

        def _parse_dt(val: Any) -> datetime:
            if isinstance(val, datetime):
                return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
            parsed = datetime.fromisoformat(str(val))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

        db_sim_res = await db.execute(
            select(SimulationRun)
            .where(SimulationRun.id == req.simulation_id, SimulationRun.user_id == user.id)
            .limit(1)
        )
        db_sim = db_sim_res.scalar_one_or_none()
        sim: Optional[Dict[str, Any]] = None
        if db_sim is not None:
            exp_dt = db_sim.expires_at if db_sim.expires_at.tzinfo else db_sim.expires_at.replace(tzinfo=timezone.utc)
            if exp_dt <= now:
                await db.delete(db_sim)
                await db.commit()
                SIMULATION_STORE.pop(req.simulation_id, None)
                raise ValueError("Simulation not found or expired")
            raw_blocks = json.loads(db_sim.after_blocks_json or "[]")
            sim = {
                "simulation_id": db_sim.id,
                "user_id": db_sim.user_id,
                "target_date": db_sim.target_date,
                "scenario_text": db_sim.scenario_text,
                "after_blocks": [
                    {
                        **blk,
                        "start_at": _parse_dt(blk["start_at"]),
                        "end_at": _parse_dt(blk["end_at"]),
                    }
                    for blk in raw_blocks
                ],
                "cur_version": db_sim.cur_version,
            }
        else:
            mem_sim = SIMULATION_STORE.get(req.simulation_id)
            if mem_sim and mem_sim.get("user_id") == user.id:
                sim = mem_sim

        if not sim:
            raise ValueError("Simulation not found or expired")

        # Supersede old schedule
        await db.execute(
            update(Schedule)
            .where(Schedule.user_id == user.id, Schedule.status == "confirmed")
            .values(status="superseded")
        )

        block_dates = [b["start_at"].date() for b in sim["after_blocks"] if b.get("start_at")]
        sched_start_d = min(block_dates) if block_dates else sim["target_date"]
        sched_end_d = max(block_dates) if block_dates else sim["target_date"]

        new_version = sim["cur_version"] + 1
        new_sched = Schedule(
            user_id=user.id,
            version_number=new_version,
            start_date=sched_start_d,
            end_date=sched_end_d,
            status="confirmed",
            confidence_score=0.95,
            explanation_json=json.dumps({"scenario": sim["scenario_text"], "reason": "Applied What-If Simulation"})
        )
        db.add(new_sched)
        await db.flush()

        for b in sim["after_blocks"]:
            block = ScheduleBlock(
                id=str(uuid.uuid4()),
                schedule_id=new_sched.id,
                block_type=b.get("block_type", "TASK_SESSION"),
                reference_id=b.get("reference_id"),
                title=b["title"],
                start_at=b["start_at"],
                end_at=b["end_at"],
                is_locked=b.get("is_locked", False)
            )
            db.add(block)

        if db_sim is not None:
            await db.delete(db_sim)
        await db.commit()
        # Evict disposable cache entry if present
        SIMULATION_STORE.pop(req.simulation_id, None)

        return WhatIfApplyResponse(
            simulation_id=req.simulation_id,
            active_schedule_version=new_version,
            status="promoted_to_confirmed",
            message=f"Scenario '{sim['scenario_text']}' applied successfully as confirmed schedule version {new_version}."
        )

    def _infer_date_from_prompt(self, text: str, default_date: date) -> date:
        lower = text.lower()
        if "tomorrow" in lower:
            return default_date + timedelta(days=1)
        for idx, day in enumerate(self.DAYS):
            if day.lower() in lower:
                days_ahead = idx - default_date.weekday()
                if days_ahead <= 0:
                    days_ahead += 7
                return default_date + timedelta(days=days_ahead)
        return default_date

    def _parse_scenario_window(self, text: str, target_date: date, now: datetime) -> tuple[datetime, datetime, int]:
        lower = text.lower()
        # Check "afternoon off"
        if "afternoon" in lower and ("off" in lower or "leave" in lower or "free" in lower):
            s = datetime.combine(target_date, time(13, 0), tzinfo=timezone.utc)
            e = datetime.combine(target_date, time(18, 0), tzinfo=timezone.utc)
            return s, e, 300

        # Check explicit time range "from 2pm to 5pm"
        m_range = re.search(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|-)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", lower)
        if m_range:
            sh, sm = self._parse_time(m_range.group(1))
            eh, em = self._parse_time(m_range.group(2))
            s = datetime.combine(target_date, time(sh, sm), tzinfo=timezone.utc)
            e = datetime.combine(target_date, time(eh, em), tzinfo=timezone.utc)
            if e <= s:
                e += timedelta(days=1)
            dur = max(15, int((e - s).total_seconds() // 60))
            return s, e, dur

        # Default fallback: 2 hour window starting at 2:00 PM
        s = datetime.combine(target_date, time(14, 0), tzinfo=timezone.utc)
        e = s + timedelta(hours=2)
        return s, e, 120

    def _parse_time(self, raw: str) -> tuple[int, int]:
        m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", raw.strip().lower())
        if not m:
            return 14, 0
        h = int(m.group(1))
        mins = int(m.group(2) or 0)
        meridiem = m.group(3)
        if meridiem == "pm" and h < 12:
            h += 12
        elif meridiem == "am" and h == 12:
            h = 0
        return h, mins

simulation_service = SimulationService()
