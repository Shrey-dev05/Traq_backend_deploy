from fastapi import APIRouter
from app.api.v1.health import router as health_router
from app.api.v1.auth import router as auth_router
from app.api.v1.routines import router as routines_router
from app.api.v1.availability import router as availability_router
from app.api.v1.tasks import router as tasks_router
from app.api.v1.schedules import router as schedules_router
from app.api.v1.lifecycle import router as lifecycle_router
from app.api.v1.task_memory import router as task_memory_router
from app.api.v1.agent import router as agent_router
from app.api.v1.productivity import router as productivity_router
from app.api.v1.integrations import router as integrations_router
from app.api.v1.simulation import router as simulation_router
from app.api.v1.ai import router as ai_router
from app.api.v1.voice import router as voice_router
from app.api.v1.milestones import router as milestones_router
from app.api.v1.reminders import router as reminders_router
from app.api.v1.devices import router as devices_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(auth_router, prefix="/auth", tags=["Auth & Profile"])
api_router.include_router(routines_router, prefix="/routines", tags=["Routines & Onboarding"])
api_router.include_router(availability_router, prefix="/availability", tags=["Availability Engine"])
api_router.include_router(tasks_router, prefix="/tasks", tags=["Task Intake & Management"])
api_router.include_router(lifecycle_router, prefix="/tasks", tags=["Task Lifecycle & Sessions"])
api_router.include_router(schedules_router, prefix="/schedules", tags=["Intelligent Scheduling Optimizer"])
api_router.include_router(task_memory_router, prefix="/task-memory", tags=["Persistent Task Memory & Sunday Recovery"])
api_router.include_router(agent_router, prefix="/agent", tags=["Central Agent Orchestrator & Autonomy"])
api_router.include_router(productivity_router, prefix="/productivity", tags=["Productivity Intelligence & Calibration"])
api_router.include_router(integrations_router, prefix="/integrations", tags=["Multimodal Intake & Calendar Sync"])
api_router.include_router(simulation_router, prefix="/simulation", tags=["What-If Simulation Sandbox & Burnout Guard"])
api_router.include_router(ai_router, prefix="/ai", tags=["Groq AI Runtime & Connectivity"])
api_router.include_router(voice_router, prefix="/voice", tags=["Voice Intelligence (Whisper STT)"])
api_router.include_router(milestones_router, prefix="/milestones", tags=["Weekly & Long-Term Milestones"])
api_router.include_router(reminders_router, prefix="/reminders", tags=["Quick Reminders"])
api_router.include_router(devices_router, prefix="/devices", tags=["Device Installations & Push Tokens"])
