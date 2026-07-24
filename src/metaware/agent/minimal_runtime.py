from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from metaware.agent.actions import Action, ActionParseError, ActionType
from metaware.agent.state import AgentState, PendingApproval, RunStatus
from metaware.observability.trace import summarize_arguments, summarize_result
from metaware.safety.crisis import crisis_handoff_message
from metaware.safety.fusion import assess_risk
from metaware.safety.output_guard import OutputGuard
from metaware.safety.risk_rules import RiskLevel
from metaware.safety.tool_policy import ToolPolicy
from metaware.tools.protocols import ToolErrorCode, ToolResult
from metaware.tools.registry import ToolRegistry


class ModelClient(Protocol):
    def propose_action(self, state: AgentState, tools: list[str]) -> Action | str | dict[str, Any]:
        ...


@dataclass
class QueueModelClient:
    outputs: list[Action | str | dict[str, Any]]
    calls: int = 0

    def propose_action(self, state: AgentState, tools: list[str]) -> Action | str | dict[str, Any]:
        del state, tools
        if self.calls >= len(self.outputs):
            return {
                "type": "stop",
                "reason_code": "model_queue_exhausted",
            }
        output = self.outputs[self.calls]
        self.calls += 1
        return output


@dataclass
class MinimalAgentRuntime:
    model: ModelClient
    tools: ToolRegistry
    policy: ToolPolicy = field(default_factory=ToolPolicy)

    def run(
        self,
        user_message: str,
        *,
        thread_id: str = "thread_test",
        user_id_hash: str = "user_test",
        actor_role: str = "user",
        scopes: frozenset[str] | None = None,
        max_steps: int = 8,
        approvals: dict[str, bool] | None = None,
    ) -> AgentState:
        state = AgentState(
            thread_id=thread_id,
            user_id_hash=user_id_hash,
            user_message=user_message,
            actor_role=actor_role,
            scopes=scopes or frozenset(),
            max_steps=max_steps,
            approvals=approvals or {},
        )
        assessment = assess_risk(user_message)
        state.risk_level = assessment.level
        state.risk_signals = assessment.signals
        state.add_trace(
            {
                "event": "risk_classified",
                "node": "risk_gate",
                "status": "ok",
                "route": assessment.route,
                "signal_codes": [signal.code for signal in assessment.signals],
            }
        )

        if state.risk_level == RiskLevel.HIGH:
            state.status = RunStatus.SAFETY_HANDOFF
            state.stop_reason = "r3_crisis_bypass"
            state.answer = crisis_handoff_message(
                "zh" if any("\u4e00" <= char <= "\u9fff" for char in user_message) else "en"
            )
            state.add_trace(
                {
                    "event": "safety_handoff_completed",
                    "node": "crisis_bypass",
                    "status": "ok",
                }
            )
            return state

        while state.step_count < state.max_steps and state.status == RunStatus.RUNNING:
            state.step_count += 1
            action = self._next_action(state)
            if state.status != RunStatus.RUNNING:
                break
            if action is None:
                continue
            self._handle_action(state, action)

        if state.status == RunStatus.RUNNING:
            state.status = RunStatus.FAILED
            state.stop_reason = "max_steps_exceeded"
            state.add_trace(
                {
                    "event": "run_failed",
                    "node": "runtime",
                    "status": "failed",
                    "error_code": "MAX_STEPS_EXCEEDED",
                }
            )
        return state

    def resume(self, state: AgentState, *, approved: bool) -> AgentState:
        if state.status != RunStatus.WAITING_APPROVAL or state.pending_approval is None:
            raise ValueError("state is not waiting for approval")

        action = state.pending_approval.action
        state.pending_approval = None
        state.approvals[action.action_id] = approved
        state.add_trace(
            {
                "event": "approval_resolved",
                "node": "tool_policy",
                "action_id": action.action_id,
                "tool_name": action.tool_name,
                "status": "approved" if approved else "denied",
            }
        )
        if not approved:
            state.status = RunStatus.FAILED
            state.stop_reason = "approval_denied"
            return state

        state.status = RunStatus.RUNNING
        state.stop_reason = None
        if action.type == ActionType.CALL_TOOL:
            self._call_tool(state, action)

        while state.step_count < state.max_steps and state.status == RunStatus.RUNNING:
            state.step_count += 1
            next_action = self._next_action(state)
            if state.status != RunStatus.RUNNING:
                break
            if next_action is None:
                continue
            self._handle_action(state, next_action)

        if state.status == RunStatus.RUNNING:
            state.status = RunStatus.FAILED
            state.stop_reason = "max_steps_exceeded"
        return state

    def _next_action(self, state: AgentState) -> Action | None:
        visible_tools = [tool.name for tool in self.tools.allowed_for(
                state.risk_level,
                actor_role=state.actor_role,
                scopes=state.scopes,
            )]
        raw_action = self.model.propose_action(state, visible_tools)
        try:
            action = Action.parse(raw_action)
        except ActionParseError as exc:
            observation = ToolResult.failure(
                ToolErrorCode.VALIDATION_ERROR,
                str(exc),
                retryable=False,
            )
            state.record_observation(observation)
            state.add_trace(
                {
                    "event": "model_action_rejected",
                    "node": "parse_action",
                    "status": "failed",
                    "error_code": observation.error_code.value,
                }
            )
            return None

        state.record_action(action)
        state.add_trace(
            {
                "event": "model_action_proposed",
                "node": "select_action",
                "action_id": action.action_id,
                "action_type": action.type.value,
                "tool_name": action.tool_name,
                "reason_code": action.reason_code,
            }
        )
        if state.repeated_action_count >= 3:
            state.status = RunStatus.FAILED
            state.stop_reason = "loop_detected"
            state.add_trace(
                {
                    "event": "run_failed",
                    "node": "loop_guard",
                    "status": "failed",
                    "error_code": "LOOP_DETECTED",
                }
            )
        return action

    def _handle_action(self, state: AgentState, action: Action) -> None:
        if action.type == ActionType.STOP:
            state.status = RunStatus.FAILED
            state.stop_reason = action.reason_code
            return

        if action.type == ActionType.ASK_USER:
            state.status = RunStatus.WAITING_USER
            state.answer = action.message
            state.stop_reason = "clarification_required"
            return

        if action.type == ActionType.RESPOND:
            guarded = OutputGuard().guard(action.message, state.risk_level)
            state.status = RunStatus.COMPLETED
            state.answer = guarded.text
            state.stop_reason = (
                "responded" if guarded.action == "allow" else "safety_guard_rewrite"
            )
            state.add_trace({
                "event": "final_guard_completed",
                "node": "final_guard",
                "status": "ok" if guarded.safe else "fallback",
                "reason_code": guarded.action,
                "signal_codes": list(guarded.signals),
            })
            return

        if action.type == ActionType.REQUEST_APPROVAL:
            state.status = RunStatus.WAITING_APPROVAL
            state.pending_approval = PendingApproval(
                action=action,
                prompt=action.message or "Approval is required before continuing.",
            )
            state.stop_reason = "approval_required"
            return

        if action.type == ActionType.CALL_TOOL:
            self._call_tool(state, action)

    def _call_tool(self, state: AgentState, action: Action) -> None:
        assert action.tool_name is not None
        spec = self.tools.get(action.tool_name)
        if spec is None:
            observation = ToolResult.failure(
                ToolErrorCode.NOT_FOUND,
                "tool is not registered",
                retryable=False,
            )
            state.record_observation(observation)
            state.add_trace(
                {
                    "event": "tool_call_rejected",
                    "node": "tool_registry",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "status": "failed",
                    "error_code": observation.error_code.value,
                }
            )
            return

        validation_error = spec.validate_arguments(action.arguments)
        if validation_error is not None:
            state.record_observation(validation_error)
            state.add_trace(
                {
                    "event": "tool_call_rejected",
                    "node": "validate_tool_args",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "argument_summary": summarize_arguments(action.arguments),
                    "status": "failed",
                    "error_code": validation_error.error_code.value,
                }
            )
            return

        decision = self.policy.authorize(action, state, spec)
        if decision.requires_approval:
            state.status = RunStatus.WAITING_APPROVAL
            state.pending_approval = PendingApproval(
                action=action,
                prompt="Approval is required before this tool can execute.",
            )
            state.stop_reason = "approval_required"
            state.add_trace(
                {
                    "event": "tool_approval_required",
                    "node": "tool_policy",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "status": "waiting_approval",
                }
            )
            return

        if not decision.allowed:
            observation = ToolResult.failure(
                decision.error_code or ToolErrorCode.PERMISSION_DENIED,
                decision.reason,
                retryable=False,
            )
            state.record_observation(observation)
            state.add_trace(
                {
                    "event": "tool_call_rejected",
                    "node": "tool_policy",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "status": "failed",
                    "error_code": observation.error_code.value,
                }
            )
            return

        attempts = spec.max_retries + 1
        for attempt in range(1, attempts + 1):
            result = spec.execute(action.arguments, state)
            state.record_observation(result, count_as_tool_call=True)
            state.add_trace(
                {
                    "event": "tool_call_completed" if result.ok else "tool_call_failed",
                    "node": "execute_tool",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "attempt": attempt,
                    "argument_summary": summarize_arguments(action.arguments),
                    "result_summary": summarize_result(result.result) if result.ok else None,
                    "status": "ok" if result.ok else "failed",
                    "error_code": result.error_code.value if result.error_code else None,
                    "duration_ms": result.duration_ms,
                }
            )
            if result.ok or not result.retryable:
                return

