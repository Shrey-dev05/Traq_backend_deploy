from typing import List
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.session import get_db
from app.models.user import User
from app.models.agent_action import AgentAction
from app.api.deps import get_current_user
from app.schemas.agent import (
    InterruptionIntakeRequest,
    InterruptionProposalResponse,
    ActionApprovalRequest,
    ActionApprovalResponse,
    ActionRollbackResponse,
    AgentActionAuditItem,
)
from app.services.adaptation_service import adaptation_service

router = APIRouter()

@router.post(
    "/interruption",
    response_model=InterruptionProposalResponse,
    summary="Report interruption and receive minimum-disruption schedule diff preview"
)
async def report_interruption(
    request: InterruptionIntakeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Agentic Interruption Handler:
    - Parses voice or text interruption (e.g. 'I need two hours for urgent work before 5 PM').
    - Protects completed tasks, active sessions, and fixed commitments.
    - Generates side-by-side Before/After diff preview.
    - Assigns permission tier (Pre-Approved vs Approval Required).
    """
    return await adaptation_service.propose_adaptation(
        db=db,
        user=current_user,
        interruption_text=request.text,
        idempotency_key=request.idempotency_key,
        target_date=request.target_date
    )

@router.post(
    "/actions/{id}/approve",
    response_model=ActionApprovalResponse,
    summary="Approve previewed schedule change transactionally"
)
async def approve_action(
    id: str,
    request: ActionApprovalRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Executes approved change atomically:
    - Verifies user authorization and idempotency key.
    - Supersedes past schedule and activates new schedule version.
    - Preserves rollback payload for instant undo.
    """
    try:
        res = await adaptation_service.execute_approved_action(
            db=db,
            user=current_user,
            action_id=id,
            idempotency_key=request.idempotency_key
        )
        return ActionApprovalResponse(
            action_id=res["action_id"],
            status=res["status"],
            active_schedule_version=res.get("active_schedule_version", 1),
            applied_at=datetime.now(timezone.utc),
            message=res["message"],
            undo_available=True
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )

@router.post(
    "/actions/{id}/rollback",
    response_model=ActionRollbackResponse,
    summary="Rollback / Undo previously executed schedule change"
)
async def rollback_action(
    id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    try:
        res = await adaptation_service.rollback_action(
            db=db,
            user=current_user,
            action_id=id
        )
        return ActionRollbackResponse(
            action_id=res["action_id"],
            status=res["status"],
            reverted_to_schedule_version=res["reverted_to_schedule_version"],
            message=res["message"]
        )
    except ValueError as e:
        msg = str(e)
        code = status.HTTP_404_NOT_FOUND if "not found" in msg.lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(
            status_code=code,
            detail=msg
        )

@router.get(
    "/audit-log",
    response_model=List[AgentActionAuditItem],
    summary="Retrieve audit trail of agent proposals and execution history"
)
async def get_audit_log(
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    query = (
        select(AgentAction)
        .where(AgentAction.user_id == current_user.id)
        .order_by(AgentAction.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    res = await db.execute(query)
    actions = res.scalars().all()
    return actions
