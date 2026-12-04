import base64
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional, Any, Union
import bcrypt
from cryptography.fernet import Fernet, InvalidToken
from jose import jwt, JWTError
from app.core.config import settings


def _get_fernet() -> Fernet:
    """Derive deterministic Fernet key from server SECRET_KEY for encrypting user secrets at rest."""
    digest = hashlib.sha256(settings.SECRET_KEY.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str) -> str:
    """Encrypt sensitive user credentials before persisting to DB."""
    cleaned = (plaintext or "").strip()
    if not cleaned:
        return ""
    return _get_fernet().encrypt(cleaned.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: Optional[str]) -> Optional[str]:
    """Decrypt persisted user credentials safely without leaking errors."""
    if not ciphertext:
        return None
    try:
        decrypted = _get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8").strip()
        return decrypted or None
    except (InvalidToken, Exception):
        return None


def mask_api_key(key: Optional[str]) -> Optional[str]:
    """Return non-sensitive preview of a user's API key (e.g., gsk_••••abcd)."""
    cleaned = (key or "").strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "••••" + cleaned[-2:]
    prefix = cleaned[:4] if cleaned.startswith("gsk_") else cleaned[:3]
    return f"{prefix}••••{cleaned[-4:]}"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8")
        )
    except Exception:
        return False

def get_password_hash(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")

def create_access_token(subject: Union[str, Any], expires_delta: Optional[timedelta] = None) -> str:
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode = {
        "sub": str(subject),
        "exp": expire,
        "iat": datetime.now(timezone.utc)
    }
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt

def decode_access_token(token: str) -> Optional[dict]:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        return payload
    except JWTError:
        return None
