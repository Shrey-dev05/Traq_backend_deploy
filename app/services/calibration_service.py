from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.models.user import User
from app.models.task import Task, TaskSession
from app.models.productivity import ProductivityProfile
from app.schemas.productivity import (
    ProductivityProfileResponse,
    ProductivityProfileUpdateRequest,
    CalibratedTaskResponse,
)

class CalibrationService:
    """
    Productivity Intelligence & Calibration Service.
    Tracks user chronotype, energy windows, estimation bias, and completion patterns.
    Calibrates task durations deterministically based on historical actual-to-estimated ratios.
    """

    CHRONOTYPE_DEFAULTS = {
        "morning_lark": {
            "energy_peak_start": "08:30",
            "energy_peak_end": "12:00",
            "afternoon_dip_start": "13:30",
            "afternoon_dip_end": "15:30",
        },
        "night_owl": {
            "energy_peak_start": "17:00",
            "energy_peak_end": "21:00",
            "afternoon_dip_start": "12:00",
            "afternoon_dip_end": "14:00",
        },
        "biphasic": {
            "energy_peak_start": "09:30",
            "energy_peak_end": "12:30",
            "afternoon_dip_start": "14:00",
            "afternoon_dip_end": "16:00",
        },
        "steady": {
            "energy_peak_start": "10:00",
            "energy_peak_end": "14:00",
            "afternoon_dip_start": "15:00",
            "afternoon_dip_end": "16:30",
        }
    }

    async def get_or_create_profile(self, db: AsyncSession, user: User) -> ProductivityProfile:
        res = await db.execute(select(ProductivityProfile).where(ProductivityProfile.user_id == user.id))
        profile = res.scalar_one_or_none()
        if not profile:
            profile = ProductivityProfile(
                user_id=user.id,
                chronotype="morning_lark",
                energy_peak_start="08:30",
                energy_peak_end="12:00",
                afternoon_dip_start="13:30",
                afternoon_dip_end="15:30",
                estimation_bias_ratio=1.0,
                deep_work_bias_ratio=1.2,
                shallow_work_bias_ratio=1.0,
                tasks_completed_count=0,
                tasks_postponed_count=0,
                total_minutes_logged=0,
                hourly_completion_heatmap_json="{}"
            )
            db.add(profile)
            await db.commit()
            await db.refresh(profile)
        return profile

    async def update_profile(
        self,
        db: AsyncSession,
        user: User,
        update_data: ProductivityProfileUpdateRequest
    ) -> ProductivityProfile:
        profile = await self.get_or_create_profile(db, user)

        if update_data.chronotype:
            if update_data.chronotype not in self.CHRONOTYPE_DEFAULTS:
                raise ValueError(f"Unsupported chronotype: {update_data.chronotype}")
            profile.chronotype = update_data.chronotype
            defaults = self.CHRONOTYPE_DEFAULTS[update_data.chronotype]
            profile.energy_peak_start = update_data.energy_peak_start or defaults["energy_peak_start"]
            profile.energy_peak_end = update_data.energy_peak_end or defaults["energy_peak_end"]
            profile.afternoon_dip_start = update_data.afternoon_dip_start or defaults["afternoon_dip_start"]
            profile.afternoon_dip_end = update_data.afternoon_dip_end or defaults["afternoon_dip_end"]
            if update_data.focus_windows is None:
                profile.focus_windows = [
                    {
                        "start": profile.energy_peak_start,
                        "end": profile.energy_peak_end,
                        "label": "Focus Block 1",
                    }
                ]

        if update_data.focus_windows is not None:
            normalized_blocks: List[Dict[str, str]] = []
            for idx, blk in enumerate(update_data.focus_windows):
                s_val = blk.start.strip()[:5]
                e_val = blk.end.strip()[:5]
                sh, sm = map(int, s_val.split(":"))
                eh, em = map(int, e_val.split(":"))
                if (eh * 60 + em) > (sh * 60 + sm):
                    normalized_blocks.append(
                        {
                            "start": f"{sh:02d}:{sm:02d}",
                            "end": f"{eh:02d}:{em:02d}",
                            "label": (blk.label or f"Focus Block {idx + 1}").strip()[:64],
                        }
                    )
            normalized_blocks.sort(key=lambda item: item["start"])
            profile.focus_windows = normalized_blocks
            if normalized_blocks:
                profile.energy_peak_start = normalized_blocks[0]["start"]
                profile.energy_peak_end = normalized_blocks[0]["end"]
        elif not update_data.chronotype:
            changed_peak = False
            if update_data.energy_peak_start:
                profile.energy_peak_start = update_data.energy_peak_start
                changed_peak = True
            if update_data.energy_peak_end:
                profile.energy_peak_end = update_data.energy_peak_end
                changed_peak = True
            if changed_peak:
                existing_blocks = profile.focus_windows
                if len(existing_blocks) <= 1:
                    profile.focus_windows = [
                        {
                            "start": profile.energy_peak_start,
                            "end": profile.energy_peak_end,
                            "label": "Focus Block 1",
                        }
                    ]
                else:
                    existing_blocks[0]["start"] = profile.energy_peak_start
                    existing_blocks[0]["end"] = profile.energy_peak_end
                    profile.focus_windows = existing_blocks
            if update_data.afternoon_dip_start:
                profile.afternoon_dip_start = update_data.afternoon_dip_start
            if update_data.afternoon_dip_end:
                profile.afternoon_dip_end = update_data.afternoon_dip_end

        await db.commit()
        await db.refresh(profile)
        return profile

    async def recalibrate_from_history(self, db: AsyncSession, user: User) -> ProductivityProfile:
        """
        Recomputes calibration bias ratios from completed TaskSessions.
        Deterministic empirical calculation (Zero LLM guesswork).
        """
        profile = await self.get_or_create_profile(db, user)

        # Query all completed sessions for this user's tasks
        sessions_res = await db.execute(
            select(TaskSession, Task)
            .join(Task, TaskSession.task_id == Task.id)
            .where(
                Task.user_id == user.id,
                TaskSession.status.in_(["completed", "COMPLETED"]),
            )
        )
        session_rows = sessions_res.all()

        if not session_rows:
            return profile

        total_actual = 0
        total_allocated = 0
        deep_actual = 0
        deep_allocated = 0
        shallow_actual = 0
        shallow_allocated = 0

        # Rebuild heatmap deterministically from full session history (avoid unbounded inflation)
        heatmap: Dict[str, int] = {}

        for session, task in session_rows:
            planned_mins = max(
                10,
                int((session.planned_end_at - session.planned_start_at).total_seconds() // 60),
            )
            if session.actual_start_at and session.actual_end_at:
                actual = max(
                    5,
                    int((session.actual_end_at - session.actual_start_at).total_seconds() // 60),
                )
            else:
                actual = planned_mins

            total_actual += actual
            total_allocated += planned_mins

            if task.cognitive_load == "deep_work":
                deep_actual += actual
                deep_allocated += planned_mins
            else:
                shallow_actual += actual
                shallow_allocated += planned_mins

            # Heatmap tracking
            ref_start = session.actual_start_at or session.planned_start_at
            if ref_start:
                h_str = str(ref_start.hour)
                heatmap[h_str] = heatmap.get(h_str, 0) + 1

        # Calculate new bias ratios (capped between 0.7x and 2.5x to prevent distortion)
        if total_allocated > 0:
            profile.estimation_bias_ratio = round(max(0.7, min(2.5, total_actual / total_allocated)), 2)

        if deep_allocated > 0:
            profile.deep_work_bias_ratio = round(max(0.7, min(2.5, deep_actual / deep_allocated)), 2)

        if shallow_allocated > 0:
            profile.shallow_work_bias_ratio = round(max(0.7, min(2.5, shallow_actual / shallow_allocated)), 2)

        profile.tasks_completed_count = len(session_rows)
        profile.total_minutes_logged = total_actual
        profile.heatmap = heatmap

        await db.commit()
        await db.refresh(profile)
        return profile

    async def calibrate_task(self, db: AsyncSession, user: User, task: Task) -> CalibratedTaskResponse:
        profile = await self.get_or_create_profile(db, user)

        bias = profile.deep_work_bias_ratio if task.cognitive_load == "deep_work" else profile.shallow_work_bias_ratio
        raw_calibrated = task.estimated_duration * bias
        # Round up to nearest 15-minute slot with minimum session constraint
        calibrated_mins = max(task.min_session_duration, int(round(raw_calibrated / 15.0) * 15))

        if task.cognitive_load == "deep_work":
            rec_window = f"Peak Focus Hours ({profile.energy_peak_start} - {profile.energy_peak_end})"
            reasoning = f"Deep work calibrated by {bias}x based on historical focus sessions; scheduled during peak energy window."
        else:
            rec_window = f"Routine / Afternoon Hours ({profile.afternoon_dip_start} - {profile.afternoon_dip_end})"
            reasoning = f"Shallow/administrative work calibrated by {bias}x; ideal for post-lunch or transition windows."

        return CalibratedTaskResponse(
            task_id=task.id,
            title=task.title,
            original_estimated_duration=task.estimated_duration,
            cognitive_load=task.cognitive_load,
            calibrated_duration=calibrated_mins,
            applied_bias_ratio=bias,
            recommended_window=rec_window,
            reasoning=reasoning
        )

    def generate_accuracy_summary(self, profile: ProductivityProfile) -> str:
        deep_bias = profile.deep_work_bias_ratio
        if deep_bias > 1.15:
            pct = int(round((deep_bias - 1.0) * 100))
            return f"You consistently underestimate deep work by {pct}%. We calibrate your schedule with extra buffer."
        elif deep_bias < 0.85:
            pct = int(round((1.0 - deep_bias) * 100))
            return f"You complete deep work {pct}% faster than estimated! We pack high-leverage focus sessions tighter."
        else:
            return "Your time estimates are remarkably accurate (within 10% of logged actuals)."

calibration_service = CalibrationService()
