from contextlib import asynccontextmanager
import inspect
import time
import uuid
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.core.logging import setup_logging, logger, request_id_ctx
from app.api.v1.health import health_check, readiness_check
from app.api.v1.router import api_router
from app.db.session import get_db, init_db, dispose_db
from app.schemas.health import HealthCheck

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    settings.validate_production()
    logger.info("Initializing database tables...")
    await init_db()
    logger.info("Database initialized successfully.")
    try:
        yield
    finally:
        await dispose_db()
        logger.info("Application shutdown complete.")

_fastapi_kwargs = {
    "title": settings.PROJECT_NAME,
    "version": settings.VERSION,
    "description": "Backend API for Adaptive Life Scheduler - Mobile-First AI Personal Scheduling System",
    "docs_url": "/docs" if settings.should_expose_docs else None,
    "redoc_url": "/redoc" if settings.should_expose_docs else None,
    "openapi_url": "/openapi.json" if settings.should_expose_docs else None,
    "lifespan": lifespan,
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(**_fastapi_kwargs)

# CORS & Compression Middleware
_wildcard_cors = "*" in settings.BACKEND_CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=not _wildcard_cors,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=500)

# Security Headers, Correlation ID & Request Timing Middleware
@app.middleware("http")
async def add_security_headers_middleware(request, call_next):
    req_id = (request.headers.get("X-Request-ID") or "").strip()[:64] or str(uuid.uuid4())
    token = request_id_ctx.set(req_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.exception(
            "Unhandled error method=%s path=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            elapsed_ms,
        )
        raise
    finally:
        request_id_ctx.reset(token)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "method=%s path=%s status=%s duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

# Include API Router
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/health", response_model=HealthCheck, tags=["Health"], summary="Root Liveness Probe")
async def root_health(db: AsyncSession = Depends(get_db)):
    return await health_check(db=db)


@app.get("/ready", response_model=HealthCheck, tags=["Health"], summary="Root Readiness Probe")
async def root_ready(db: AsyncSession = Depends(get_db)):
    return await readiness_check(db=db)


@app.get("/", tags=["Root"])
async def root():
    return {
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs_url": "/docs" if settings.should_expose_docs else None,
        "health_url": "/health",
        "ready_url": "/ready",
    }
