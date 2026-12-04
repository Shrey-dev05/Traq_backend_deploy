from collections import OrderedDict, deque
from datetime import timedelta
import time
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.ai.groq_service import groq_service
from app.core.config import settings
from app.core.security import encrypt_secret, get_password_hash, verify_password, create_access_token
from app.db.session import get_db
from app.models.user import User, UserPreference
from app.schemas.auth import SignupRequest, LoginRequest, Token
from app.schemas.user import UserResponse, UserPreferenceResponse, UserPreferenceUpdate
from app.api.deps import get_current_user
from app.services.availability_service import AvailabilityEngine

router = APIRouter()


class _AuthRateLimiter:
    """Bounded in-memory sliding-window limiter for auth endpoints."""

    def __init__(self, max_buckets: int = 2048) -> None:
        self._max_buckets = max_buckets
        self._buckets: "OrderedDict[str, deque[float]]" = OrderedDict()

    def clear(self) -> None:
        self._buckets.clear()

    def check_and_record(self, key: str, limit: int, window_seconds: int) -> None:
        if not settings.AUTH_RATE_LIMIT_ENABLED or limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - max(1, window_seconds)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(bucket[0] + window_seconds - now) + 1)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many authentication attempts. Please try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
        self._buckets.move_to_end(key)
        while len(self._buckets) > self._max_buckets:
            self._buckets.popitem(last=False)


auth_rate_limiter = _AuthRateLimiter()


def _client_ip(raw_request: Request) -> str:
    forwarded = raw_request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    return raw_request.client.host if raw_request.client else "unknown"


@router.post("/signup", response_model=Token, status_code=status.HTTP_201_CREATED, summary="Register user account")
async def signup(request: SignupRequest, raw_request: Request, db: AsyncSession = Depends(get_db)):
    ip = _client_ip(raw_request)
    normalized_email = request.email.lower()
    auth_rate_limiter.check_and_record(
        f"signup:ip:{ip}", settings.AUTH_RATE_LIMIT_IP_MAX, settings.AUTH_RATE_LIMIT_WINDOW_SECONDS
    )
    auth_rate_limiter.check_and_record(
        f"signup:{ip}:{normalized_email}",
        settings.AUTH_RATE_LIMIT_MAX_ATTEMPTS,
        settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )
    # Check existing email
    result = await db.execute(select(User).where(User.email == normalized_email))
    if result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists"
        )
    
    # Create user
    new_user = User(
        email=request.email.lower(),
        hashed_password=get_password_hash(request.password),
        full_name=request.full_name,
        timezone=request.timezone
    )
    db.add(new_user)
    await db.flush()

    # Create default user preference
    preferences = UserPreference(
        user_id=new_user.id,
        default_sleep_start="23:00",
        default_sleep_end="07:00",
        max_daily_focus_minutes=360,
        min_break_between_tasks=15,
        autonomy_tier="APPROVAL_REQUIRED",
        sunday_recovery_enabled=True
    )
    db.add(preferences)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists",
        )
    await db.refresh(new_user)

    # Issue access token
    token = create_access_token(subject=new_user.id)
    return Token(
        access_token=token,
        token_type="bearer",
        user_id=new_user.id,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    )

@router.post("/login", response_model=Token, summary="Authenticate and obtain JWT token")
async def login(request: LoginRequest, raw_request: Request, db: AsyncSession = Depends(get_db)):
    ip = _client_ip(raw_request)
    normalized_email = request.email.lower()
    auth_rate_limiter.check_and_record(
        f"login:ip:{ip}", settings.AUTH_RATE_LIMIT_IP_MAX, settings.AUTH_RATE_LIMIT_WINDOW_SECONDS
    )
    auth_rate_limiter.check_and_record(
        f"login:{ip}:{normalized_email}",
        settings.AUTH_RATE_LIMIT_MAX_ATTEMPTS,
        settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )
    result = await db.execute(select(User).where(User.email == normalized_email))
    user = result.scalar_one_or_none()

    if not user or not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    token = create_access_token(subject=user.id)
    return Token(
        access_token=token,
        token_type="bearer",
        user_id=user.id,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    )

@router.get("/me", response_model=UserResponse, summary="Get current user profile and preferences")
async def get_profile(current_user: User = Depends(get_current_user)):
    return current_user

@router.put("/preferences", response_model=UserPreferenceResponse, summary="Update scheduling preferences")
async def update_preferences(
    update_data: UserPreferenceUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(select(UserPreference).where(UserPreference.user_id == current_user.id))
    pref = result.scalar_one_or_none()
    
    if not pref:
        pref = UserPreference(user_id=current_user.id)
        db.add(pref)
    
    update_dict = update_data.model_dump(exclude_unset=True)
    raw_groq_key = update_dict.pop("groq_api_key", None)
    for field, val in update_dict.items():
        if val is None:
            # Non-nullable columns cannot accept explicit JSON nulls
            continue
        if field in ("default_sleep_start", "default_sleep_end") and isinstance(val, str):
            mins = AvailabilityEngine.time_to_minutes(val)
            val = AvailabilityEngine.minutes_to_time(mins)
        setattr(pref, field, val)

    pending_groq_action: tuple[str, Optional[str]] | None = None
    if raw_groq_key is not None:
        cleaned_key = raw_groq_key.strip()
        if not cleaned_key:
            pref.groq_api_key_encrypted = None
            pending_groq_action = ("clear", None)
        else:
            if not cleaned_key.startswith("gsk_"):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Groq API keys must start with 'gsk_'.",
                )
            pref.groq_api_key_encrypted = encrypt_secret(cleaned_key)
            pending_groq_action = ("set", cleaned_key)

    await db.commit()
    await db.refresh(pref)
    if pending_groq_action is not None:
        action, key_val = pending_groq_action
        if action == "clear":
            groq_service.clear_user_api_key(current_user.id)
        elif key_val is not None:
            groq_service.set_user_api_key(current_user.id, key_val)
    return pref
