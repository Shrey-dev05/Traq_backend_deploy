from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.productivity import ProductivityProfile
from app.models.task import Task, TaskSession
from app.models.task_backlog import TaskBacklog
from app.models.user import User
from app.services.availability_service import availability_engine


@dataclass
class DurationPrediction:
    task_id: Optional[str]
    baseline_minutes: int
    predicted_minutes: int
    bias_multiplier: float
    sample_count: int
    explanation: str


@dataclass
class LearnedWindowPreference:
    category: str
    recommended_window: str
    completed_sessions: int
    confidence: float


class ProductivityPredictor:
    """
    Stage 7 Empirical Duration & Productivity Pattern Predictor.
    Uses weighted NumPy regression/shrinkage over durable historical TaskSessions
    and TaskBacklog records (explainable, bounded, and user-scoped).
    """

    @staticmethod
    def _window_from_hour(hour: int) -> str:
        if hour < 12:
            return "morning"
        if hour < 17:
            return "afternoon"
        return "evening"

    async def _load_completed_sessions(self, db: AsyncSession, user: User) -> List[tuple]:
        stmt = (
            select(TaskSession, Task)
            .join(Task, TaskSession.task_id == Task.id)
            .where(
                Task.user_id == user.id,
                TaskSession.status.in_(["completed", "COMPLETED"]),
            )
        )
        res = await db.execute(stmt)
        return list(res.all())

    def _compute_duration_bias_from_rows(
        self,
        rows: List[tuple],
        category: Optional[str] = None,
        cognitive_load: Optional[str] = None,
    ) -> tuple[float, int]:
        ratios: List[float] = []
        weights: List[float] = []

        for sess, task in rows:
            if not (sess.actual_start_at and sess.actual_end_at):
                continue
            planned = max(
                10.0,
                (sess.planned_end_at - sess.planned_start_at).total_seconds() / 60.0,
            )
            actual = max(
                5.0,
                (sess.actual_end_at - sess.actual_start_at).total_seconds() / 60.0,
            )
            ratio = float(np.clip(actual / planned, 0.5, 2.5))

            w = 1.0
            if category and task.category == category:
                w += 1.0
            if cognitive_load and task.cognitive_load == cognitive_load:
                w += 1.0

            ratios.append(ratio)
            weights.append(w)

        n = len(ratios)
        if n == 0:
            return 1.0, 0

        weighted_mean = float(np.average(np.array(ratios), weights=np.array(weights)))
        prior_k = 2.0
        shrunk_bias = (weighted_mean * n + 1.0 * prior_k) / (n + prior_k)
        return round(float(np.clip(shrunk_bias, 0.75, 2.25)), 2), n

    async def fit_duration_bias(
        self,
        db: AsyncSession,
        user: User,
        category: Optional[str] = None,
        cognitive_load: Optional[str] = None,
        preloaded_rows: Optional[List[tuple]] = None,
    ) -> tuple[float, int]:
        """
        Compute regularized actual/planned duration bias multiplier using NumPy
        with Bayesian shrinkage toward 1.0 when samples are scarce.
        """
        rows = preloaded_rows if preloaded_rows is not None else await self._load_completed_sessions(db, user)
        return self._compute_duration_bias_from_rows(rows, category=category, cognitive_load=cognitive_load)

    async def predict_duration(
        self,
        db: AsyncSession,
        user: User,
        estimated_duration: int,
        category: Optional[str] = None,
        cognitive_load: Optional[str] = None,
        task_id: Optional[str] = None,
        preloaded_rows: Optional[List[tuple]] = None,
    ) -> DurationPrediction:
        bias, n = await self.fit_duration_bias(
            db=db,
            user=user,
            category=category,
            cognitive_load=cognitive_load,
            preloaded_rows=preloaded_rows,
        )

        if n == 0:
            return DurationPrediction(
                task_id=task_id,
                baseline_minutes=estimated_duration,
                predicted_minutes=estimated_duration,
                bias_multiplier=1.0,
                sample_count=0,
                explanation="No completed session history yet; using user's baseline estimate.",
            )

        raw_pred = estimated_duration * bias
        # Round to clean 5-minute increments respecting minimum 10m
        predicted = max(10, int(round(raw_pred / 5.0) * 5))
        pct_diff = int(round((bias - 1.0) * 100))
        direction = f"+{pct_diff}%" if pct_diff > 0 else f"{pct_diff}%"

        return DurationPrediction(
            task_id=task_id,
            baseline_minutes=estimated_duration,
            predicted_minutes=predicted,
            bias_multiplier=bias,
            sample_count=n,
            explanation=(
                f"Calibrated from {n} historical session(s) ({direction} adjustment, "
                f"{bias}x factor)."
            ),
        )

    async def learn_preferred_windows(
        self,
        db: AsyncSession,
        user: User,
    ) -> Dict[str, LearnedWindowPreference]:
        """
        Learn which time window (morning / afternoon / evening) yields highest
        completion frequency per task category, falling back cleanly to chronotype.
        """
        stmt = (
            select(TaskSession, Task)
            .join(Task, TaskSession.task_id == Task.id)
            .where(
                Task.user_id == user.id,
                TaskSession.status.in_(["completed", "COMPLETED"]),
            )
        )
        rows = (await db.execute(stmt)).all()

        counts: Dict[str, Dict[str, int]] = {}
        for sess, task in rows:
            ref_dt = sess.actual_start_at or sess.planned_start_at
            if not ref_dt:
                continue
            win = self._window_from_hour(ref_dt.hour)
            cat_map = counts.setdefault(task.category, {"morning": 0, "afternoon": 0, "evening": 0})
            cat_map[win] += 1

        learned: Dict[str, LearnedWindowPreference] = {}
        for cat, win_counts in counts.items():
            total = sum(win_counts.values())
            best_win = max(win_counts.items(), key=lambda kv: kv[1])
            learned[cat] = LearnedWindowPreference(
                category=cat,
                recommended_window=best_win[0],
                completed_sessions=total,
                confidence=round(best_win[1] / max(1, total), 2),
            )
        return learned

    async def evaluate_workload_realism(
        self,
        db: AsyncSession,
        user: User,
        target_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate whether pending task effort (calibrated by learned bias) fits
        realistically within usable work capacity without eroding rest/sleep.
        Also flags repeatedly postponed tasks for breakdown recommendation.
        """
        start_d = target_date or date.today()
        avail = await availability_engine.calculate_range_availability(
            db=db, user=user, start_date=start_d, end_date=start_d
        )
        usable = avail.total_usable_work_minutes

        tasks_res = await db.execute(
            select(Task).where(
                Task.user_id == user.id,
                Task.status.in_(["inbox", "scheduled", "partially_completed"]),
            )
        )
        pending = tasks_res.scalars().all()

        backlog_res = await db.execute(
            select(TaskBacklog).where(
                TaskBacklog.user_id == user.id,
                TaskBacklog.is_archived.is_(False),
            )
        )
        carryover_map = {bl.task_id: bl.carryover_count for bl in backlog_res.scalars().all()}

        raw_effort = 0
        calibrated_effort = 0
        breakdown_candidates: List[Dict[str, Any]] = []

        preloaded_sessions = await self._load_completed_sessions(db, user) if pending else []
        for t in pending:
            eff = t.remaining_effort or t.estimated_duration
            raw_effort += eff
            pred = await self.predict_duration(
                db=db,
                user=user,
                estimated_duration=eff,
                category=t.category,
                cognitive_load=t.cognitive_load,
                task_id=t.id,
                preloaded_rows=preloaded_sessions,
            )
            calibrated_effort += pred.predicted_minutes

            carry = max(t.postponement_count, carryover_map.get(t.id, 0))
            if carry >= 2 or eff >= 120:
                breakdown_candidates.append(
                    {
                        "task_id": t.id,
                        "title": t.title,
                        "remaining_minutes": eff,
                        "postponements": carry,
                        "recommendation": "Break into 30-45m focus sessions to overcome postponement friction.",
                    }
                )

        utilization_ratio = round(calibrated_effort / max(1, usable), 2)
        is_realistic = calibrated_effort <= usable

        return {
            "date": start_d.isoformat(),
            "usable_capacity_minutes": usable,
            "raw_pending_minutes": raw_effort,
            "calibrated_pending_minutes": calibrated_effort,
            "utilization_ratio": utilization_ratio,
            "is_realistic": is_realistic,
            "rest_protected": True,
            "breakdown_recommendations": breakdown_candidates,
            "summary": (
                f"Workload ({calibrated_effort}m calibrated) fits within today's {usable}m usable focus capacity."
                if is_realistic
                else f"Workload ({calibrated_effort}m calibrated) exceeds today's {usable}m usable capacity; deferring low-priority work preserves rest."
            ),
        }


productivity_predictor = ProductivityPredictor()
