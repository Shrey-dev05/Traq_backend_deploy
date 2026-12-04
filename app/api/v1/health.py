import re
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from app.core.logging import logger
from app.db.session import get_db
from app.schemas.health import HealthCheck
from app.core.config import settings

router = APIRouter()


def _redact_db_error(exc: Exception) -> str:
    """Return a credential-safe exception summary for server logs."""
    sanitized = re.sub(r"://[^@\s]+@", "://***@", str(exc))
    return f"{type(exc).__name__}: {sanitized[:200]}"


@router.get("/health", response_model=HealthCheck, summary="System Health and Database Status")
async def health_check(db: AsyncSession = Depends(get_db)):
    db_status = "healthy"
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Health database check failed (%s)", _redact_db_error(exc))
        db_status = "unhealthy"

    return HealthCheck(
        status="operational" if db_status == "healthy" else "degraded",
        project=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        database=db_status
    )


@router.get("/ready", response_model=HealthCheck, summary="Readiness probe returning 503 if database is unreachable")
async def readiness_check(db: AsyncSession = Depends(get_db)):
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Readiness database check failed (%s)", _redact_db_error(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database not ready",
        ) from exc

    return HealthCheck(
        status="operational",
        project=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        database="healthy",
    )
