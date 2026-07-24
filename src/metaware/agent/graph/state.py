from __future__ import annotations

from typing import Any, TypedDict

from metaware.agent.actions import Action
from metaware.agent.state import AgentState, PendingApproval, RunStatus
from metaware.safety.risk_rules import RiskLevel, RiskSignal
from metaware.tools.protocols import ToolErrorCode, ToolResult


class GraphState(TypedDict, total=False):
    thread_id: str
    user_id_hash: str
    user_message: str
    actor_role: str
    scopes: list[str]
    run_id: str
    risk_level: str
    risk_signals: list[dict[str, str]]
    status: str
    max_steps: int
    step_count: int
    tool_call_count: int
    actions: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    answer: str | None
    stop_reason: str | None
    pending_action: dict[str, Any] | None
    approvals: dict[str, bool]
    current_action: dict[str, Any] | None
    last_action_fingerprint: str | None
    repeated_action_count: int
    trace: list[dict[str, Any]]
    route: str
    executed_results: dict[str, dict[str, Any]]


def action_to_dict(action: Action) -> dict[str, Any]:
    return {
        "type": action.type.value,
        "reason_code": action.reason_code,
        "action_id": action.action_id,
        "tool_name": action.tool_name,
        "arguments": action.arguments,
        "message": action.message,
        "expected_observation": action.expected_observation,
    }


def result_to_dict(result: ToolResult) -> dict[str, Any]:
    return {
        "ok": result.ok,
        "result": result.result,
        "error_code": result.error_code.value if result.error_code else None,
        "error_message": result.error_message,
        "retryable": result.retryable,
        "duration_ms": result.duration_ms,
        "trace_id": result.trace_id,
    }


def result_from_dict(value: dict[str, Any]) -> ToolResult:
    error_code = value.get("error_code")
    return ToolResult(
        ok=bool(value["ok"]),
        result=dict(value.get("result", {})),
        error_code=ToolErrorCode(error_code) if error_code else None,
        error_message=value.get("error_message"),
        retryable=bool(value.get("retryable", False)),
        duration_ms=int(value.get("duration_ms", 0)),
        trace_id=str(value["trace_id"]),
    )


def state_to_domain(state: GraphState) -> AgentState:
    domain = AgentState(
        thread_id=state["thread_id"],
        user_id_hash=state["user_id_hash"],
        user_message=state["user_message"],
        actor_role=state.get("actor_role", "user"),
        scopes=frozenset(state.get("scopes", [])),
        run_id=state["run_id"],
        risk_level=RiskLevel(state.get("risk_level", RiskLevel.UNKNOWN.value)),
        status=RunStatus(state.get("status", RunStatus.RUNNING.value)),
        max_steps=int(state.get("max_steps", 8)),
        step_count=int(state.get("step_count", 0)),
        tool_call_count=int(state.get("tool_call_count", 0)),
        actions=[Action.parse(item) for item in state.get("actions", [])],
        observations=[
            result_from_dict(item) for item in state.get("observations", [])
        ],
        answer=state.get("answer"),
        stop_reason=state.get("stop_reason"),
        approvals=dict(state.get("approvals", {})),
        last_action_fingerprint=state.get("last_action_fingerprint"),
        repeated_action_count=int(state.get("repeated_action_count", 0)),
        trace=list(state.get("trace", [])),
    )
    domain.risk_signals = [
        RiskSignal(
            code=item["code"],
            matched=item["matched"],
            level=RiskLevel(item["level"]),
        )
        for item in state.get("risk_signals", [])
    ]
    pending = state.get("pending_action")
    if pending:
        domain.pending_approval = PendingApproval(
            action=Action.parse(pending),
            prompt=pending.get("message") or "Approval is required before continuing.",
        )
    return domain


def initial_graph_state(
    user_message: str,
    *,
    thread_id: str,
    user_id_hash: str,
    run_id: str,
    max_steps: int,
    actor_role: str = "user",
    scopes: frozenset[str] = frozenset(),
) -> GraphState:
    return {
        "thread_id": thread_id,
        "user_id_hash": user_id_hash,
        "user_message": user_message,
        "actor_role": actor_role,
        "scopes": sorted(scopes),
        "run_id": run_id,
        "risk_level": RiskLevel.UNKNOWN.value,
        "risk_signals": [],
        "status": RunStatus.RUNNING.value,
        "max_steps": max_steps,
        "step_count": 0,
        "tool_call_count": 0,
        "actions": [],
        "observations": [],
        "answer": None,
        "stop_reason": None,
        "pending_action": None,
        "approvals": {},
        "current_action": None,
        "last_action_fingerprint": None,
        "repeated_action_count": 0,
        "trace": [],
        "route": "risk_gate",
        "executed_results": {},
    }
