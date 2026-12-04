import asyncio
from datetime import date
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.v1.auth import auth_rate_limiter
from app.core.config import Settings, normalize_database_url_and_connect_args, settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.services.simulation_service import MAX_SIMULATIONS, SIMULATION_STORE

@pytest.mark.asyncio
async def test_user_data_isolation_and_cross_user_protection(client: AsyncClient):
    # Register User A
    user_a_data = {
        "email": "usera@example.com",
        "password": "PasswordUserA123",
        "full_name": "User Alpha",
        "timezone": "America/New_York"
    }
    resp_a = await client.post("/api/v1/auth/signup", json=user_a_data)
    token_a = resp_a.json()["access_token"]
    user_a_id = resp_a.json()["user_id"]

    # Register User B
    user_b_data = {
        "email": "userb@example.com",
        "password": "PasswordUserB456",
        "full_name": "User Beta",
        "timezone": "Europe/London"
    }
    resp_b = await client.post("/api/v1/auth/signup", json=user_b_data)
    token_b = resp_b.json()["access_token"]
    user_b_id = resp_b.json()["user_id"]

    assert user_a_id != user_b_id

    # User A updates their sleep schedule to 22:00
    headers_a = {"Authorization": f"Bearer {token_a}"}
    update_a = await client.put(
        "/api/v1/auth/preferences",
        headers=headers_a,
        json={"default_sleep_start": "22:00", "max_daily_focus_minutes": 420}
    )
    assert update_a.status_code == 200
    assert update_a.json()["default_sleep_start"] == "22:00"

    # User B queries their profile - User B's preferences MUST NOT be affected by User A
    headers_b = {"Authorization": f"Bearer {token_b}"}
    profile_b = await client.get("/api/v1/auth/me", headers=headers_b)
    assert profile_b.status_code == 200
    assert profile_b.json()["email"] == "userb@example.com"
    assert profile_b.json()["preferences"]["default_sleep_start"] == "23:00"  # Default intact

    # Tampered / Fake Token test - Must fail safely with 401
    bad_headers = {"Authorization": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.invalid.signature"}
    unauth_resp = await client.get("/api/v1/auth/me", headers=bad_headers)
    assert unauth_resp.status_code == 401


@pytest.mark.asyncio
async def test_cross_user_resource_isolation_and_scoped_idempotency(client: AsyncClient):
    auth_rate_limiter.clear()
    resp_a = await client.post(
        "/api/v1/auth/signup",
        json={"email": "iso_a@example.com", "password": "PasswordIsoA123", "full_name": "Iso A", "timezone": "UTC"},
    )
    resp_b = await client.post(
        "/api/v1/auth/signup",
        json={"email": "iso_b@example.com", "password": "PasswordIsoB456", "full_name": "Iso B", "timezone": "UTC"},
    )
    assert resp_a.status_code == 201
    assert resp_b.status_code == 201
    headers_a = {"Authorization": f"Bearer {resp_a.json()['access_token']}"}
    headers_b = {"Authorization": f"Bearer {resp_b.json()['access_token']}"}

    # Same idempotency_key across different users must succeed independently; same user returns same task
    t_a1 = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "User A Idempotent Task", "estimated_duration": 45, "idempotency_key": "shared-idem-key"},
    )
    t_a1_dup = await client.post(
        "/api/v1/tasks",
        headers=headers_a,
        json={"title": "User A Idempotent Task", "estimated_duration": 45, "idempotency_key": "shared-idem-key"},
    )
    t_b1 = await client.post(
        "/api/v1/tasks",
        headers=headers_b,
        json={"title": "User B Idempotent Task", "estimated_duration": 30, "idempotency_key": "shared-idem-key"},
    )
    assert t_a1.status_code == 201 and t_a1_dup.status_code == 201 and t_b1.status_code == 201
    assert t_a1.json()["id"] == t_a1_dup.json()["id"]
    assert t_a1.json()["id"] != t_b1.json()["id"]

    task_a_id = t_a1.json()["id"]
    # User B cannot read, mutate, or delete User A's task
    assert (await client.get(f"/api/v1/tasks/{task_a_id}", headers=headers_b)).status_code == 404
    assert (await client.put(f"/api/v1/tasks/{task_a_id}", headers=headers_b, json={"title": "Hijacked"})).status_code == 404
    assert (await client.delete(f"/api/v1/tasks/{task_a_id}", headers=headers_b)).status_code == 404

    # Milestones isolation
    ms_a = await client.post("/api/v1/milestones", headers=headers_a, json={"title": "User A Goal", "horizon": "week"})
    assert ms_a.status_code == 201
    ms_id = ms_a.json()["id"]
    assert (await client.put(f"/api/v1/milestones/{ms_id}", headers=headers_b, json={"is_completed": True})).status_code == 404
    assert (await client.delete(f"/api/v1/milestones/{ms_id}", headers=headers_b)).status_code == 404

    # Simulation isolation
    sim_a = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers_a,
        json={"scenario_text": "Take afternoon off today", "target_date": date.today().isoformat()},
    )
    assert sim_a.status_code == 200
    sim_id = sim_a.json()["simulation_id"]
    apply_by_b = await client.post("/api/v1/simulation/what-if/apply", headers=headers_b, json={"simulation_id": sim_id})
    assert apply_by_b.status_code == 400

    # Same AgentAction idempotency key across users must NOT collide globally
    act_a, act_b = await asyncio.gather(
        client.post(
            "/api/v1/agent/interruption",
            headers=headers_a,
            json={"text": "Emergency sync 30 mins", "idempotency_key": "agent-same-key"},
        ),
        client.post(
            "/api/v1/agent/interruption",
            headers=headers_b,
            json={"text": "Urgent review 30 mins", "idempotency_key": "agent-same-key"},
        ),
    )
    assert act_a.status_code == 200
    assert act_b.status_code == 200
    assert act_a.json()["action_id"] != act_b.json()["action_id"]
    assert (
        await client.post(
            f"/api/v1/agent/actions/{act_a.json()['action_id']}/approve",
            headers=headers_b,
            json={"idempotency_key": "approve-x"},
        )
    ).status_code in (400, 404)


@pytest.mark.asyncio
async def test_concurrent_schedule_optimization_multi_user_and_same_user(tmp_path):
    auth_rate_limiter.clear()
    db_file = tmp_path / "concurrent_multi_user.db"
    conc_engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(conc_engine.sync_engine, "connect")
    def _conc_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()

    conc_session_local = async_sessionmaker(
        bind=conc_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    async with conc_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    prev_override = app.dependency_overrides.get(get_db)

    async def _conc_get_db():
        async with conc_session_local() as session:
            yield session

    app.dependency_overrides[get_db] = _conc_get_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as conc_client:
            resp_a = await conc_client.post(
                "/api/v1/auth/signup",
                json={"email": "conc_a@example.com", "password": "PasswordConcA123", "full_name": "Conc A", "timezone": "UTC"},
            )
            resp_b = await conc_client.post(
                "/api/v1/auth/signup",
                json={"email": "conc_b@example.com", "password": "PasswordConcB456", "full_name": "Conc B", "timezone": "UTC"},
            )
            headers_a = {"Authorization": f"Bearer {resp_a.json()['access_token']}"}
            headers_b = {"Authorization": f"Bearer {resp_b.json()['access_token']}"}

            await conc_client.post("/api/v1/tasks", headers=headers_a, json={"title": "Alpha Deep Work", "estimated_duration": 60})
            await conc_client.post("/api/v1/tasks", headers=headers_b, json={"title": "Beta Study Block", "estimated_duration": 45})

            today_str = date.today().isoformat()
            res_a1, res_a2, res_b1 = await asyncio.gather(
                conc_client.post("/api/v1/schedules/optimize", headers=headers_a, json={"start_date": today_str, "respect_current_time": False}),
                conc_client.post("/api/v1/schedules/optimize", headers=headers_a, json={"start_date": today_str, "respect_current_time": False}),
                conc_client.post("/api/v1/schedules/optimize", headers=headers_b, json={"start_date": today_str, "respect_current_time": False}),
            )
            assert res_a1.status_code == 200
            assert res_a2.status_code == 200
            assert res_b1.status_code == 200

            titles_a = {blk["title"] for blk in res_a1.json()["blocks"]}
            titles_b = {blk["title"] for blk in res_b1.json()["blocks"]}
            assert "Alpha Deep Work" in titles_a
            assert "Beta Study Block" not in titles_a
            assert "Beta Study Block" in titles_b
            assert "Alpha Deep Work" not in titles_b
    finally:
        if prev_override is not None:
            app.dependency_overrides[get_db] = prev_override
        else:
            app.dependency_overrides.pop(get_db, None)
        await conc_engine.dispose()


@pytest.mark.asyncio
async def test_auth_rate_limiting_and_simulation_store_cap(client: AsyncClient, monkeypatch):
    auth_rate_limiter.clear()
    SIMULATION_STORE.clear()
    monkeypatch.setattr(settings, "AUTH_RATE_LIMIT_MAX_ATTEMPTS", 3)
    try:
        for _ in range(3):
            res = await client.post("/api/v1/auth/login", json={"email": "missing@example.com", "password": "WrongPassword1"})
            assert res.status_code == 401
        blocked = await client.post("/api/v1/auth/login", json={"email": "missing@example.com", "password": "WrongPassword1"})
        assert blocked.status_code == 429
    finally:
        auth_rate_limiter.clear()
    assert len(SIMULATION_STORE) <= MAX_SIMULATIONS


@pytest.mark.asyncio
async def test_production_config_guard_and_readiness_headers(client: AsyncClient):
    ready_res = await client.get("/api/v1/ready", headers={"X-Request-ID": "req-probe-123"})
    assert ready_res.status_code == 200
    assert ready_res.json()["database"] == "healthy"
    assert ready_res.headers.get("X-Request-ID") == "req-probe-123"

    # Unsafe production settings must fail validation cleanly
    with pytest.raises(ValueError):
        Settings(
            ENVIRONMENT="production",
            DEBUG=True,
            SECRET_KEY="a_very_long_unique_secret_key_for_prod_testing_1234",
            BACKEND_CORS_ORIGINS=["https://app.example.com"],
        ).validate_production()

    with pytest.raises(ValueError):
        Settings(
            ENVIRONMENT="production",
            DEBUG=False,
            SECRET_KEY="als_super_secret_dev_key_32_bytes_min_123456789",
            BACKEND_CORS_ORIGINS=["https://app.example.com"],
        ).validate_production()

    with pytest.raises(ValueError):
        Settings(
            ENVIRONMENT="production",
            DEBUG=False,
            SECRET_KEY="a_very_long_unique_secret_key_for_prod_testing_1234",
            BACKEND_CORS_ORIGINS=["*"],
        ).validate_production()

    # Valid production config passes
    prod = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        JWT_SECRET="a_very_long_unique_secret_key_for_prod_testing_1234",
        DATABASE_URL="postgresql://postgres.ref:pw@aws-0-ap-south-1.pooler.supabase.com:5432/postgres?sslmode=require",
        CORS_ORIGINS="https://app.example.com, https://admin.example.com",
    )
    prod.validate_production()
    assert prod.should_expose_docs is False
    assert prod.should_auto_create_tables is False
    assert prod.BACKEND_CORS_ORIGINS == ["https://app.example.com", "https://admin.example.com"]

    # Production must refuse SQLite DATABASE_URL
    with pytest.raises(ValueError):
        Settings(
            ENVIRONMENT="production",
            DEBUG=False,
            SECRET_KEY="a_very_long_unique_secret_key_for_prod_testing_1234",
            DATABASE_URL="sqlite+aiosqlite:///./als_dev.db",
            BACKEND_CORS_ORIGINS=["https://app.example.com"],
        ).validate_production()

    # Supabase URL normalization & asyncpg SSL handling
    import ssl as _ssl

    norm_url, c_args = normalize_database_url_and_connect_args(
        "postgres://postgres.proj:secret@aws-0-ap-south-1.pooler.supabase.com:5432/postgres?sslmode=require"
    )
    assert norm_url == "postgresql+asyncpg://postgres.proj:secret@aws-0-ap-south-1.pooler.supabase.com:5432/postgres"
    assert isinstance(c_args.get("ssl"), _ssl.SSLContext)
    assert c_args["ssl"].verify_mode == _ssl.CERT_NONE
    assert c_args["ssl"].check_hostname is False
    assert c_args.get("statement_cache_size") == 0

    tx_url, tx_args = normalize_database_url_and_connect_args(
        "postgresql://postgres.proj:secret@aws-0-ap-south-1.pooler.supabase.com:6543/postgres?pgbouncer=true"
    )
    assert tx_url == "postgresql+asyncpg://postgres.proj:secret@aws-0-ap-south-1.pooler.supabase.com:6543/postgres"
    assert isinstance(tx_args.get("ssl"), _ssl.SSLContext)
    assert tx_args["ssl"].verify_mode == _ssl.CERT_NONE
    assert tx_args.get("statement_cache_size") == 0

    # Root health & readiness probes for Render Blueprint
    root_health = await client.get("/health")
    root_ready = await client.get("/ready")
    assert root_health.status_code == 200
    assert root_ready.status_code == 200


@pytest.mark.asyncio
async def test_what_if_simulation_survives_process_restart(client: AsyncClient):
    auth_rate_limiter.clear()
    resp = await client.post(
        "/api/v1/auth/signup",
        json={"email": "restart@example.com", "password": "PasswordRestart123", "full_name": "Restart User", "timezone": "UTC"},
    )
    headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}
    sim = await client.post(
        "/api/v1/simulation/what-if",
        headers=headers,
        json={"scenario_text": "Take afternoon off today", "target_date": date.today().isoformat()},
    )
    assert sim.status_code == 200
    sim_id = sim.json()["simulation_id"]

    # Simulate Render sleep/restart wiping in-memory dict
    SIMULATION_STORE.clear()

    applied = await client.post(
        "/api/v1/simulation/what-if/apply",
        headers=headers,
        json={"simulation_id": sim_id},
    )
    assert applied.status_code == 200
    assert applied.json()["status"] == "promoted_to_confirmed"
