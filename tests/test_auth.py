import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_signup_success(client: AsyncClient):
    payload = {
        "email": "user1@example.com",
        "password": "strongPassword123",
        "full_name": "Test User One",
        "timezone": "America/New_York"
    }
    response = await client.post("/api/v1/auth/signup", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert "user_id" in data

@pytest.mark.asyncio
async def test_signup_duplicate_email(client: AsyncClient):
    payload = {
        "email": "duplicate@example.com",
        "password": "strongPassword123"
    }
    r1 = await client.post("/api/v1/auth/signup", json=payload)
    assert r1.status_code == 201

    r2 = await client.post("/api/v1/auth/signup", json=payload)
    assert r2.status_code == 409
    assert "already exists" in r2.json()["detail"]

@pytest.mark.asyncio
async def test_login_success(client: AsyncClient):
    signup_data = {
        "email": "login_user@example.com",
        "password": "correctPassword999"
    }
    await client.post("/api/v1/auth/signup", json=signup_data)

    login_resp = await client.post("/api/v1/auth/login", json=signup_data)
    assert login_resp.status_code == 200
    token_data = login_resp.json()
    assert "access_token" in token_data

@pytest.mark.asyncio
async def test_login_invalid_password(client: AsyncClient):
    signup_data = {
        "email": "wrong_pw_user@example.com",
        "password": "correctPassword999"
    }
    await client.post("/api/v1/auth/signup", json=signup_data)

    bad_login = await client.post("/api/v1/auth/login", json={
        "email": "wrong_pw_user@example.com",
        "password": "wrongPassword123"
    })
    assert bad_login.status_code == 401

@pytest.mark.asyncio
async def test_get_current_user_profile(client: AsyncClient):
    signup_data = {
        "email": "profile_user@example.com",
        "password": "mySecurePassword123",
        "full_name": "Alex Profile"
    }
    signup_resp = await client.post("/api/v1/auth/signup", json=signup_data)
    token = signup_resp.json()["access_token"]

    # Authenticated request
    headers = {"Authorization": f"Bearer {token}"}
    me_resp = await client.get("/api/v1/auth/me", headers=headers)
    assert me_resp.status_code == 200
    user_data = me_resp.json()
    assert user_data["email"] == "profile_user@example.com"
    assert user_data["full_name"] == "Alex Profile"
    assert user_data["preferences"] is not None
    assert user_data["preferences"]["autonomy_tier"] == "APPROVAL_REQUIRED"

@pytest.mark.asyncio
async def test_unauthenticated_request_fails(client: AsyncClient):
    resp = await client.get("/api/v1/auth/me")
    assert resp.status_code == 401
