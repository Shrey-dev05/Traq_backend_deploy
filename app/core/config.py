import json
from pathlib import Path
import ssl
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from pydantic_settings import BaseSettings
from pydantic import Field, model_validator

BACKEND_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DEV_SECRET = "als_super_secret_dev_key_32_bytes_min_123456789"


def _build_require_ssl_context() -> ssl.SSLContext:
    """Create a TLS context that encrypts traffic without CA verification (matches libpq sslmode=require)."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def normalize_database_url_and_connect_args(raw_url: str) -> Tuple[str, Dict[str, Any]]:
    """
    Normalize standard PostgreSQL / Supabase Pooler URIs for SQLAlchemy Async + asyncpg:
    - Converts postgres:// or postgresql:// -> postgresql+asyncpg://
    - Translates ?sslmode=... query params into asyncpg-compatible connect_args['ssl']
    - Disables asyncpg statement cache for Supabase PgBouncer / Supavisor poolers
    - Preserves SQLite URIs with check_same_thread=False
    """
    cleaned = (raw_url or "").strip()
    if cleaned.startswith("sqlite"):
        return cleaned, {"check_same_thread": False}

    if cleaned.startswith("postgres://"):
        cleaned = "postgresql+asyncpg://" + cleaned[len("postgres://"):]
    elif cleaned.startswith("postgresql://"):
        cleaned = "postgresql+asyncpg://" + cleaned[len("postgresql://"):]

    parsed = urlparse(cleaned)
    query_items = parse_qsl(parsed.query, keep_blank_values=True)
    filtered_items: List[Tuple[str, str]] = []
    connect_args: Dict[str, Any] = {}
    uses_pgbouncer = False

    for key, val in query_items:
        lower_k = key.lower()
        lower_v = (val or "").strip().lower()
        if lower_k == "sslmode":
            if lower_v in ("require", "prefer", "allow"):
                connect_args["ssl"] = _build_require_ssl_context()
            elif lower_v == "verify-ca":
                ca_ctx = ssl.create_default_context()
                ca_ctx.check_hostname = False
                connect_args["ssl"] = ca_ctx
            elif lower_v == "verify-full":
                connect_args["ssl"] = ssl.create_default_context()
            elif lower_v == "disable":
                connect_args["ssl"] = False
            continue
        if lower_k == "pgbouncer":
            if lower_v in ("1", "true", "yes", "on"):
                uses_pgbouncer = True
            continue
        if lower_k == "channel_binding":
            continue
        filtered_items.append((key, val))

    hostname = (parsed.hostname or "").lower()
    if "ssl" not in connect_args and "supabase" in hostname:
        connect_args["ssl"] = _build_require_ssl_context()

    if uses_pgbouncer or "pooler.supabase" in hostname or parsed.port == 6543:
        connect_args["statement_cache_size"] = 0

    normalized_url = urlunparse(
        parsed._replace(query=urlencode(filtered_items, doseq=True))
    )
    return normalized_url, connect_args


class Settings(BaseSettings):
    PROJECT_NAME: str = "Adaptive Life Scheduler"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Environment
    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    # Security
    SECRET_KEY: str = _DEFAULT_DEV_SECRET
    JWT_SECRET: Optional[str] = Field(default=None, repr=False)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days for mobile UX
    AUTH_RATE_LIMIT_ENABLED: bool = True
    AUTH_RATE_LIMIT_MAX_ATTEMPTS: int = 20
    AUTH_RATE_LIMIT_WINDOW_SECONDS: int = 60
    AUTH_RATE_LIMIT_IP_MAX: int = 120
    EXPOSE_API_DOCS: Optional[bool] = None
    AUTO_CREATE_TABLES: Optional[bool] = None
    GOOGLE_WEB_CLIENT_ID: Optional[str] = None
    ENABLE_REMOTE_EXPO_PUSH: bool = False

    # Scheduling / Free-Tier Safeguards
    SCHEDULER_MAX_TASKS: int = 80
    SCHEDULER_MAX_HORIZON_DAYS: int = 14

    @model_validator(mode="after")
    def _reconcile_aliases(self) -> "Settings":
        if (
            self.SECRET_KEY == _DEFAULT_DEV_SECRET
            and self.JWT_SECRET
            and self.JWT_SECRET.strip()
        ):
            self.SECRET_KEY = self.JWT_SECRET.strip()

        if self.CORS_ORIGINS and self.BACKEND_CORS_ORIGINS == ["*"]:
            raw_cors = self.CORS_ORIGINS.strip()
            if raw_cors.startswith("["):
                parsed_cors = json.loads(raw_cors)
                if isinstance(parsed_cors, list):
                    self.BACKEND_CORS_ORIGINS = [str(o).strip() for o in parsed_cors if str(o).strip()]
            else:
                self.BACKEND_CORS_ORIGINS = [o.strip() for o in raw_cors.split(",") if o.strip()]
        return self

    @property
    def is_production(self) -> bool:
        return (self.ENVIRONMENT or "").strip().lower() == "production"

    @property
    def should_expose_docs(self) -> bool:
        if self.EXPOSE_API_DOCS is not None:
            return bool(self.EXPOSE_API_DOCS)
        return not self.is_production

    @property
    def should_auto_create_tables(self) -> bool:
        if self.AUTO_CREATE_TABLES is not None:
            return bool(self.AUTO_CREATE_TABLES)
        if self.DATABASE_URL.strip().startswith("sqlite"):
            return True
        return not self.is_production

    def validate_production(self) -> None:
        """Fail fast on unsafe configuration when running in production."""
        if not self.is_production:
            return
        if self.DEBUG:
            raise ValueError("DEBUG must be false when ENVIRONMENT=production.")
        secret = (self.SECRET_KEY or "").strip()
        if (
            not secret
            or secret == _DEFAULT_DEV_SECRET
            or secret.startswith("replace_with")
            or len(secret) < 32
        ):
            raise ValueError(
                "SECRET_KEY must be set to a unique >=32-char secret when ENVIRONMENT=production."
            )
        if not (self.DATABASE_URL or "").strip():
            raise ValueError("DATABASE_URL must be configured when ENVIRONMENT=production.")
        if self.DATABASE_URL.strip().startswith("sqlite"):
            raise ValueError(
                "SQLite DATABASE_URL is not supported on ephemeral Render production instances; configure Supabase PostgreSQL."
            )
        if "*" in self.BACKEND_CORS_ORIGINS:
            raise ValueError("BACKEND_CORS_ORIGINS must not contain '*' when ENVIRONMENT=production.")

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./als_dev.db"

    # CORS
    BACKEND_CORS_ORIGINS: List[str] = ["*"]
    CORS_ORIGINS: Optional[str] = None

    # Groq Hosted AI Configuration (Server-Side Only)
    GROQ_API_KEY: Optional[str] = Field(default=None, repr=False)
    GROQ_PRIMARY_MODEL: str = "openai/gpt-oss-120b"
    GROQ_FAST_MODEL: str = "openai/gpt-oss-20b"
    GROQ_STT_MODEL: str = "whisper-large-v3-turbo"
    GROQ_TIMEOUT_SECONDS: float = 30.0

    # Stage 8 Reliability, Backoff & Quota Controls
    GROQ_MAX_RETRIES: int = 2
    GROQ_RETRY_BASE_DELAY_SECONDS: float = 0.4
    GROQ_RETRY_MAX_DELAY_SECONDS: float = 4.0
    GROQ_USER_DAILY_REQUEST_LIMIT: int = 250
    GROQ_ORG_DAILY_TOKEN_LIMIT: int = 500000

    model_config = {
        "case_sensitive": True,
        "env_file": str(BACKEND_ROOT / ".env"),
        "extra": "ignore",
    }


settings = Settings()
