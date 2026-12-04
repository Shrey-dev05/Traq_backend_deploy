from datetime import datetime, timedelta, timezone
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.config import settings
from app.memory.context_retrieval import context_retrieval_service
from app.models.task import Task, TaskSession
from app.models.user import User
from app.productivity.prediction import productivity_predictor
from app.services.calibration_service import calibration_service


async def _get_auth_headers(client: AsyncClient, email: str) -> dict:
    payload = {"email": email, "password": "strongPassword123"}
    await client.post("/api/v1/auth/signup", json=payload)
    login_resp = await client.post("/api/v1/auth/login", json=payload)
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_empirical_learning_recalibration_and_ortools_personalization(client: AsyncClient):
    from conftest import TestAsyncSessionLocal

    headers = await _get_auth_headers(client, "stage7_learning@example.com")

    # Seed 3 completed study sessions that systematically took 90m instead of 60m planned (1.5x)
    # in the afternoon (14:00)
    async with TestAsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.email == "stage7_learning@example.com"))).scalar_one()

        for idx in range(3):
            t = Task(
                user_id=user.id,
                title=f"Past Study Task {idx}",
                category="study",
                priority="P2",
                cognitive_load="deep_work",
                estimated_duration=60,
                remaining_effort=0,
                status="completed",
            )
            db.add(t)
            await db.flush()

            base_day = datetime(2026, 11, 25 + idx, 14, 0, tzinfo=timezone.utc)
            sess = TaskSession(
                task_id=t.id,
                user_id=user.id,
                planned_start_at=base_day,
                planned_end_at=base_day + timedelta(minutes=60),
                actual_start_at=base_day,
                actual_end_at=base_day + timedelta(minutes=90),
                status="completed",
            )
            db.add(sess)
        await db.commit()

        # 1. Verify recalibrate_from_history updates bias ratios accurately
        profile = await calibration_service.recalibrate_from_history(db, user)
        assert profile.deep_work_bias_ratio == 1.5
        assert profile.tasks_completed_count == 3

        # 2. Verify ProductivityPredictor predicts longer duration & learns afternoon window for 'study'
        pred = await productivity_predictor.predict_duration(
            db=db, user=user, estimated_duration=60, category="study", cognitive_load="deep_work"
        )
        assert pred.sample_count == 3
        assert pred.bias_multiplier > 1.15
        assert pred.predicted_minutes > 60

        windows = await productivity_predictor.learn_preferred_windows(db, user)
        assert "study" in windows
        assert windows["study"].recommended_window == "afternoon"

    # 3. Create a new 60m study task and run OR-Tools schedule generation:
    #    OR-Tools applies the learned calibrated duration!
    new_t = await client.post(
        "/api/v1/tasks",
        headers=headers,
        json={
            "title": "New Study Module",
            "category": "study",
            "cognitive_load": "deep_work",
            "estimated_duration": 60,
            "priority": "P1",
        },
    )
    assert new_t.status_code == 201

    sched_resp = await client.post("/api/v1/schedules/optimize", headers=headers, json={})
    assert sched_resp.status_code == 200
    sched = sched_resp.json()
    assert sched["objective_diagnostics"]["personalization_calibrated_tasks"] >= 1
    placed_block = next(b for b in sched["blocks"] if b["title"] == "New Study Module")
    assert placed_block["duration_minutes"] > 60


@pytest.mark.asyncio
async def test_postponement_breakdown_recommendation_and_context_isolation(client: AsyncClient):
    from conftest import TestAsyncSessionLocal

    headers_a = await _get_auth_headers(client, "stage7_mem_a@example.com")
    await _get_auth_headers(client, "stage7_mem_b@example.com")

    async with TestAsyncSessionLocal() as db:
        user_a = (await db.execute(select(User).where(User.email == "stage7_mem_a@example.com"))).scalar_one()
        user_b = (await db.execute(select(User).where(User.email == "stage7_mem_b@example.com"))).scalar_one()

        t_a = Task(
            user_id=user_a.id,
            title="Repeatedly Postponed Refactor",
            category="work",
            priority="P2",
            cognitive_load="deep_work",
            estimated_duration=150,
            remaining_effort=150,
            postponement_count=3,
            status="inbox",
        )
        db.add(t_a)
        await db.commit()

        realism_a = await productivity_predictor.evaluate_workload_realism(db, user_a)
        assert realism_a["rest_protected"] is True
        assert len(realism_a["breakdown_recommendations"]) == 1
        assert realism_a["breakdown_recommendations"][0]["task_id"] == t_a.id

        # User B context contains zero items from User A
        ctx_b = await context_retrieval_service.get_planning_context(db, user_b)
        assert ctx_b["unresolved_backlog_count"] == 0
        assert len(ctx_b["workload_realism"]["breakdown_recommendations"]) == 0


@pytest.mark.asyncio
async def test_stage7_endpoints_auth_and_live_feedback_interpretation(client: AsyncClient):
    assert (await client.get("/api/v1/productivity/predictions")).status_code == 401
    assert (
        await client.post(
            "/api/v1/productivity/feedback",
            json={"feedback_text": "Too tired after 3 PM"},
        )
    ).status_code == 401

    headers = await _get_auth_headers(client, "stage7_feedback@example.com")

    pred_resp = await client.get("/api/v1/productivity/predictions", headers=headers)
    assert pred_resp.status_code == 200
    assert "overall_bias_multiplier" in pred_resp.json()
    assert "workload_realism" in pred_resp.json()

    fb_resp = await client.post(
        "/api/v1/productivity/feedback",
        headers=headers,
        json={
            "feedback_text": "I keep underestimating coding tasks and pushing them off when scheduled right after lunch."
        },
    )
    assert fb_resp.status_code == 200, fb_resp.text
    fb_data = fb_resp.json()
    assert settings.GROQ_FAST_MODEL in fb_data["model_used"]
    assert len(fb_data["interpretation"]["summary"]) > 0
    assert len(fb_data["interpretation"]["actionable_tips"]) >= 1
