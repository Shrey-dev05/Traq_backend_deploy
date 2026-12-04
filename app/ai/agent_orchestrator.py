from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.groq_service import sanitize_sensitive_text
from app.ai.model_router import AIOperation, ModelRouter, model_router
from app.ai.prompts import AGENT_ORCHESTRATOR_SYSTEM_PROMPT
from app.ai.tool_registry import (
    ToolPermissionError,
    ToolRegistry,
    ToolValidationError,
    tool_registry,
)
from app.core.logging import logger
from app.models.agent_action import AgentAction
from app.models.user import User


class AgentOrchestrator:
    """
    Bounded sequential agent loop connecting Groq tool calling with ToolRegistry.
    - Enforces user authentication, ownership, and permission bounds.
    - Validates every tool invocation with Pydantic before service execution.
    - Prevents duplicate identical tool calls and caps maximum reasoning iterations.
    - Persists audit records without leaking secrets.
    """

    HARD_MAX_ITERATIONS = 8
    MAX_TOOL_RESULT_CHARS = 3500

    def __init__(
        self,
        router: Optional[ModelRouter] = None,
        registry: Optional[ToolRegistry] = None,
    ):
        self._router = router or model_router
        self._registry = registry or tool_registry

    @staticmethod
    def _canonical_signature(tool_name: str, raw_arguments: Any) -> Tuple[str, str]:
        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments.strip() or "{}")
                return (tool_name, json.dumps(parsed, sort_keys=True, separators=(",", ":")))
            except Exception:
                return (tool_name, raw_arguments.strip())
        if isinstance(raw_arguments, dict):
            return (tool_name, json.dumps(raw_arguments, sort_keys=True, separators=(",", ":")))
        return (tool_name, str(raw_arguments))

    async def _record_audit_log(
        self,
        db: AsyncSession,
        user: User,
        tool_name: str,
        outcome_status: str,
        permission_tier: str,
        payload: Dict[str, Any],
    ) -> None:
        action = AgentAction(
            user_id=user.id,
            idempotency_key=f"orchestrator-{uuid.uuid4()}",
            tool_called=tool_name[:64],
            permission_tier=permission_tier,
            execution_status=outcome_status,
        )
        action.proposed_payload = payload
        db.add(action)
        await db.commit()

    async def run(
        self,
        db: AsyncSession,
        user: User,
        instruction: str,
        max_iterations: int = 5,
        allow_write: bool = True,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        bounded_iters = max(1, min(max_iterations, self.HARD_MAX_ITERATIONS))
        tools_param = self._registry.to_groq_tools()

        system_ctx = json.dumps(
            {
                "user_timezone": user.timezone or "UTC",
                "today_utc": datetime.now(timezone.utc).date().isoformat(),
                "allow_write_tools": allow_write,
                "extra_context": context or {},
            }
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_ORCHESTRATOR_SYSTEM_PROMPT},
            {
                "role": "system",
                "content": f"Runtime session context (authenticated user): {system_ctx}",
            },
            {"role": "user", "content": instruction.strip()},
        ]

        seen_calls: Set[Tuple[str, str]] = set()
        tool_trace: List[Dict[str, Any]] = []
        models_used: List[str] = []
        pending_approval_action_id: Optional[str] = None
        termination_reason = "completed"
        final_reply = ""
        iterations_used = 0

        for step in range(1, bounded_iters + 1):
            iterations_used = step
            routed = await self._router.execute_chat(
                operation=AIOperation.AGENT_PLANNING,
                messages=messages,
                tools=tools_param,
                tool_choice="auto",
                max_completion_tokens=2048,
                user_id=user.id,
            )
            models_used.append(routed.executed_model)

            choice_msg = routed.raw_response.choices[0].message if routed.raw_response.choices else None
            tool_calls = getattr(choice_msg, "tool_calls", None) or []

            if not tool_calls:
                final_reply = routed.content or "I could not generate a complete response for that request. Please rephrase and retry."
                termination_reason = "approval_required" if pending_approval_action_id else "completed"
                break

            # Append assistant tool_calls message for multi-turn continuity
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": getattr(choice_msg, "content", None) or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)

            # Sequential execution of requested tool calls (Rule 10)
            for tc in tool_calls:
                t_name = tc.function.name
                t_args = tc.function.arguments or "{}"
                sig = self._canonical_signature(t_name, t_args)

                if sig in seen_calls:
                    dup_payload = {
                        "ok": False,
                        "duplicate_prevented": True,
                        "message": f"Duplicate call to '{t_name}' with identical arguments prevented.",
                    }
                    tool_trace.append(
                        {
                            "step": step,
                            "tool_name": t_name,
                            "status": "duplicate_prevented",
                            "requires_approval": False,
                            "duplicate_prevented": True,
                            "summary": dup_payload["message"],
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": t_name,
                            "content": json.dumps(dup_payload),
                        }
                    )
                    continue

                seen_calls.add(sig)

                tool_def = self._registry.get(t_name)
                perm_cat = tool_def.permission_category if tool_def else "unknown"

                try:
                    result_data = await self._registry.execute_tool(
                        db=db,
                        user=user,
                        tool_name=t_name,
                        raw_arguments=t_args,
                        allow_write=allow_write,
                    )
                    outcome_status = "executed"
                    requires_approval = bool(result_data.get("requires_user_approval")) or (
                        result_data.get("status") == "pending_approval"
                    )
                    if requires_approval and result_data.get("action_id"):
                        pending_approval_action_id = result_data["action_id"]

                    if perm_cat in {"write", "approval_required"} and not result_data.get("action_id"):
                        await self._record_audit_log(
                            db=db,
                            user=user,
                            tool_name=t_name,
                            outcome_status="pending_approval" if requires_approval else "executed",
                            permission_tier="APPROVAL_REQUIRED" if requires_approval else "SAFE_WRITE",
                            payload={"step": step, "result_keys": sorted(result_data.keys())},
                        )

                    serialized = json.dumps({"ok": True, "result": result_data})
                    if len(serialized) > self.MAX_TOOL_RESULT_CHARS:
                        serialized = serialized[: self.MAX_TOOL_RESULT_CHARS] + "...(truncated)"

                    tool_trace.append(
                        {
                            "step": step,
                            "tool_name": t_name,
                            "status": outcome_status,
                            "requires_approval": requires_approval,
                            "duplicate_prevented": False,
                            "summary": f"Executed {t_name}",
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": t_name,
                            "content": serialized,
                        }
                    )

                except (ToolValidationError, ToolPermissionError) as exc:
                    err_msg = sanitize_sensitive_text(str(exc))
                    logger.warning("Agent tool call blocked (%s): %s", t_name, err_msg)
                    tool_trace.append(
                        {
                            "step": step,
                            "tool_name": t_name,
                            "status": "rejected",
                            "requires_approval": False,
                            "duplicate_prevented": False,
                            "summary": err_msg,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": t_name,
                            "content": json.dumps({"ok": False, "error": err_msg}),
                        }
                    )
                except Exception as exc:
                    await db.rollback()
                    err_msg = sanitize_sensitive_text(f"Tool execution failed: {type(exc).__name__}")
                    logger.error("Unexpected tool execution failure (%s): %s", t_name, sanitize_sensitive_text(str(exc)))
                    tool_trace.append(
                        {
                            "step": step,
                            "tool_name": t_name,
                            "status": "failed",
                            "requires_approval": False,
                            "duplicate_prevented": False,
                            "summary": err_msg,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": t_name,
                            "content": json.dumps({"ok": False, "error": err_msg}),
                        }
                    )

        else:
            # Loop completed all iterations without a final text message
            termination_reason = "max_iterations_reached"
            if not final_reply:
                final_reply = "Reached maximum agent reasoning steps. Review the executed tool trace."

        return {
            "reply": final_reply,
            "termination_reason": termination_reason,
            "iterations_used": iterations_used,
            "max_iterations": bounded_iters,
            "models_used": list(dict.fromkeys(models_used)),
            "pending_approval_action_id": pending_approval_action_id,
            "tool_trace": tool_trace,
        }


agent_orchestrator = AgentOrchestrator()
