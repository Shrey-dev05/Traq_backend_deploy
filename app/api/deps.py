from typing import AsyncGenerator
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.ai.groq_service import (
    groq_service,
    reset_request_groq_api_key,
    set_request_groq_api_key,
)
from app.core.config import settings
from app.core.security import decode_access_token, decrypt_secret
from app.db.session import get_db
from app.models.user import User

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_STR}/auth/login",
    auto_error=False
)

async def get_current_user(
    db: AsyncSession = Depends(get_db),
    token: str = Depends(oauth2_scheme)
) -> AsyncGenerator[User, None]:
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    user_id = payload["sub"]
    result = await db.execute(
        select(User).options(selectinload(User.preferences)).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or account deactivated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    decrypted_key = (
        decrypt_secret(user.preferences.groq_api_key_encrypted)
        if user.preferences and getattr(user.preferences, "groq_api_key_encrypted", None)
        else None
    )
    if decrypted_key:
        groq_service.set_user_api_key(user.id, decrypted_key)
    else:
        groq_service.clear_user_api_key(user.id)

    ctx_token = set_request_groq_api_key(decrypted_key)
    try:
        yield user
    finally:
        reset_request_groq_api_key(ctx_token)
