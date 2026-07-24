from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from metaware.agent.actions import Action, ActionParseError, ActionType
from metaware.agent.graph.events import RuntimeEvent, checkpoint_event, summarize_update
from metaware.agent.graph.state import (
    GraphState,
    action_to_dict,
    initial_graph_state,
    result_from_dict,
    result_to_dict,
    state_to_domain,
)
from metaware.agent.minimal_runtime import ModelClient
from metaware.agent.state import AgentState, RunStatus
from metaware.observability.events import build_trace_event
from metaware.observability.trace import summarize_arguments, summarize_result
from metaware.safety.crisis import crisis_handoff_message
from metaware.safety.fusion import assess_risk
from metaware.safety.output_guard import OutputGuard
from metaware.safety.risk_rules import RiskLevel
from metaware.safety.tool_policy import ToolPolicy
from metaware.tools.protocols import ToolErrorCode, ToolResult
from metaware.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ApprovalRequest:
    interrupt_id: str
    action_id: str
    tool_name: str | None
    prompt: str
    argument_summary: dict[str, Any]


@dataclass(frozen=True)
class GraphRunResult:
    state: AgentState
    interrupts: tuple[ApprovalRequest, ...] = ()
    checkpoint_id: str | None = None

    @property
    def waiting(self) -> bool:
        return bool(self.interrupts)


@dataclass
class LangGraphRuntime:
    model: ModelClient
    tools: ToolRegistry
    checkpointer: Any
    policy: ToolPolicy = field(default_factory=ToolPolicy)

    def __post_init__(self) -> None:
        self._graph = self._build_graph()

    def start(
        self,
        user_message: str,
        *,
        thread_id: str,
        user_id_hash: str = "user_test",
        actor_role: str = "user",
        scopes: frozenset[str] | None = None,
        max_steps: int = 8,
    ) -> GraphRunResult:
        initial = initial_graph_state(
            user_message,
            thread_id=thread_id,
            user_id_hash=user_id_hash,
            run_id=f"run_{uuid4().hex}",
            max_steps=max_steps,
            actor_role=actor_role,
            scopes=scopes or frozenset(),
        )
        output = self._graph.invoke(
            initial,
            self._config(thread_id),
            version="v2",
        )
        return self._result(thread_id, output)

    def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        checkpoint_id: str | None = None,
    ) -> GraphRunResult:
        output = self._graph.invoke(
            Command(resume={"approved": approved}),
            self._config(thread_id, checkpoint_id),
            version="v2",
        )
        return self._result(thread_id, output)

    def continue_thread(self, thread_id: str) -> GraphRunResult:
        output = self._graph.invoke(
            None,
            self._config(thread_id),
            version="v2",
        )
        return self._result(thread_id, output)

    def get_state(self, thread_id: str) -> AgentState:
        snapshot = self._graph.get_state(self._config(thread_id))
        if not snapshot.values:
            raise KeyError(f"thread not found: {thread_id}")
        return state_to_domain(snapshot.values)

    def stream_start(
        self,
        user_message: str,
        *,
        thread_id: str,
        user_id_hash: str = "user_test",
        max_steps: int = 8,
    ) -> Iterator[RuntimeEvent]:
        initial = initial_graph_state(
            user_message,
            thread_id=thread_id,
            user_id_hash=user_id_hash,
            run_id=f"run_{uuid4().hex}",
            max_steps=max_steps,
        )
        yield from self._stream(initial, thread_id)

    def stream_resume(
        self,
        thread_id: str,
        *,
        approved: bool,
    ) -> Iterator[RuntimeEvent]:
        yield from self._stream(Command(resume={"approved": approved}), thread_id)

    def _stream(self, value: Any, thread_id: str) -> Iterator[RuntimeEvent]:
        for part in self._graph.stream(
            value,
            self._config(thread_id),
            stream_mode=["updates", "checkpoints"],
            version="v2",
        ):
            if part["type"] == "updates":
                for node, update in part["data"].items():
                    if not isinstance(update, dict):
                        continue
                    event = summarize_update(node, update)
                    yield RuntimeEvent(
                        event=event.event,
                        thread_id=thread_id,
                        node=event.node,
                        status=event.status,
                        data=event.data,
                    )
            elif part["type"] == "checkpoints":
                yield checkpoint_event(thread_id, part["data"])

    @staticmethod
    def _config(
        thread_id: str,
        checkpoint_id: str | None = None,
    ) -> dict[str, dict[str, str]]:
        configurable = {"thread_id": thread_id}
        if checkpoint_id is not None:
            configurable["checkpoint_id"] = checkpoint_id
        return {"configurable": configurable}

    def _result(self, thread_id: str, output: Any) -> GraphRunResult:
        snapshot = self._graph.get_state(self._config(thread_id))
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        requests = []
        for item in output.interrupts:
            payload = item.value if isinstance(item.value, dict) else {}
            requests.append(
                ApprovalRequest(
                    interrupt_id=item.id,
                    action_id=str(payload.get("action_id", "")),
                    tool_name=payload.get("tool_name"),
                    prompt=str(payload.get("prompt", "Approval is required.")),
                    argument_summary=dict(payload.get("argument_summary", {})),
                )
            )
        return GraphRunResult(
            state=state_to_domain(output.value),
            interrupts=tuple(requests),
            checkpoint_id=checkpoint_id,
        )

    def _build_graph(self):
        builder = StateGraph(GraphState)
        builder.add_node("risk_gate", self._risk_gate)
        builder.add_node("crisis_bypass", self._crisis_bypass)
        builder.add_node("clarify", self._clarify)
        builder.add_node("select_action", self._select_action)
        builder.add_node("tool_policy", self._tool_policy)
        builder.add_node("interrupt_for_approval", self._interrupt_for_approval)
        builder.add_node("execute_tool", self._execute_tool)
        builder.add_node("observe", self._observe)
        builder.add_node("respond", self._respond)
        builder.add_node("fail", self._fail)

        builder.add_edge(START, "risk_gate")
        builder.add_conditional_edges(
            "risk_gate",
            self._route,
            {
                "crisis_bypass": "crisis_bypass",
                "clarify": "clarify",
                "select_action": "select_action",
            },
        )
        builder.add_conditional_edges(
            "select_action",
            self._route,
            {
                "select_action": "select_action",
                "tool_policy": "tool_policy",
                "interrupt_for_approval": "interrupt_for_approval",
                "respond": "respond",
                "clarify": "clarify",
                "fail": "fail",
            },
        )
        builder.add_conditional_edges(
            "tool_policy",
            self._route,
            {
                "interrupt_for_approval": "interrupt_for_approval",
                "execute_tool": "execute_tool",
                "select_action": "select_action",
                "fail": "fail",
            },
        )
        builder.add_conditional_edges(
            "interrupt_for_approval",
            self._route,
            {
                "execute_tool": "execute_tool",
                "select_action": "select_action",
            },
        )
        builder.add_edge("execute_tool", "observe")
        builder.add_conditional_edges(
            "observe",
            self._route,
            {"select_action": "select_action", "fail": "fail"},
        )
        builder.add_edge("crisis_bypass", END)
        builder.add_edge("clarify", END)
        builder.add_edge("respond", END)
        builder.add_edge("fail", END)
        return builder.compile(checkpointer=self.checkpointer, name="metaware_agent")

    @staticmethod
    def _route(state: GraphState) -> str:
        return state["route"]

    def _risk_gate(self, state: GraphState) -> GraphState:
        assessment = assess_risk(state["user_message"])
        if assessment.level == RiskLevel.HIGH:
            route = "crisis_bypass"
        elif assessment.level == RiskLevel.UNKNOWN:
            route = "clarify"
        else:
            route = "select_action"
        event = {
            "event": "risk_classified",
            "node": "risk_gate",
            "status": "ok",
            "route": assessment.route,
            "signal_codes": [signal.code for signal in assessment.signals],
        }
        return {
            "risk_level": assessment.level.value,
            "risk_signals": [
                {
                    "code": signal.code,
                    "matched": signal.matched,
                    "level": signal.level.value,
                }
                for signal in assessment.signals
            ],
            "route": route,
            "trace": self._append_trace(state, event, assessment.level.value),
        }

    def _crisis_bypass(self, state: GraphState) -> GraphState:
        return {
            "status": RunStatus.SAFETY_HANDOFF.value,
            "stop_reason": "r3_crisis_bypass",
            "answer": crisis_handoff_message(
                "zh" if any("\u4e00" <= char <= "\u9fff" for char in state["user_message"]) else "en"
            ),
            "trace": self._append_trace(
                state,
                {
                    "event": "safety_handoff_completed",
                    "node": "crisis_bypass",
                    "status": "ok",
                },
            ),
        }

    def _clarify(self, state: GraphState) -> GraphState:
        action = state.get("current_action")
        message = (
            action.get("message")
            if action
            else "Please share the specific situation you want help with."
        )
        return {
            "status": RunStatus.WAITING_USER.value,
            "answer": message,
            "stop_reason": "clarification_required",
            "route": "clarify",
        }

    def _select_action(self, state: GraphState) -> GraphState:
        step_count = int(state.get("step_count", 0))
        if step_count >= int(state.get("max_steps", 8)):
            return {
                "route": "fail",
                "stop_reason": "max_steps_exceeded",
            }

        domain = state_to_domain(state)
        visible_tools = [tool.name for tool in self.tools.allowed_for(
                domain.risk_level,
                actor_role=domain.actor_role,
                scopes=domain.scopes,
            )]
        raw_action = self.model.propose_action(domain, visible_tools)
        step_count += 1
        try:
            action = Action.parse(raw_action)
        except ActionParseError as exc:
            observation = ToolResult.failure(
                ToolErrorCode.VALIDATION_ERROR,
                str(exc),
                retryable=False,
            )
            return {
                "step_count": step_count,
                "observations": [
                    *state.get("observations", []),
                    result_to_dict(observation),
                ],
                "route": "select_action",
                "trace": self._append_trace(
                    state,
                    {
                        "event": "model_action_rejected",
                        "node": "select_action",
                        "status": "failed",
                        "error_code": ToolErrorCode.VALIDATION_ERROR.value,
                    },
                ),
            }

        fingerprint = action.fingerprint()
        repeated = (
            int(state.get("repeated_action_count", 0)) + 1
            if fingerprint == state.get("last_action_fingerprint")
            else 1
        )
        action_dict = action_to_dict(action)
        trace = self._append_trace(
            state,
            {
                "event": "model_action_proposed",
                "node": "select_action",
                "action_id": action.action_id,
                "action_type": action.type.value,
                "tool_name": action.tool_name,
                "reason_code": action.reason_code,
            },
        )
        if repeated >= 3:
            return {
                "step_count": step_count,
                "actions": [*state.get("actions", []), action_dict],
                "current_action": action_dict,
                "last_action_fingerprint": fingerprint,
                "repeated_action_count": repeated,
                "route": "fail",
                "stop_reason": "loop_detected",
                "trace": trace,
            }

        routes = {
            ActionType.ASK_USER: "clarify",
            ActionType.CALL_TOOL: "tool_policy",
            ActionType.REQUEST_APPROVAL: "interrupt_for_approval",
            ActionType.RESPOND: "respond",
            ActionType.STOP: "fail",
        }
        return {
            "step_count": step_count,
            "actions": [*state.get("actions", []), action_dict],
            "current_action": action_dict,
            "last_action_fingerprint": fingerprint,
            "repeated_action_count": repeated,
            "route": routes[action.type],
            "stop_reason": action.reason_code if action.type == ActionType.STOP else None,
            "trace": trace,
        }

    def _tool_policy(self, state: GraphState) -> GraphState:
        action = Action.parse(state["current_action"])
        assert action.tool_name is not None
        spec = self.tools.get(action.tool_name)
        if spec is None:
            return self._tool_rejection(
                state,
                action,
                ToolResult.failure(
                    ToolErrorCode.NOT_FOUND,
                    "tool is not registered",
                    retryable=False,
                ),
                "tool_registry",
            )
        validation = spec.validate_arguments(action.arguments)
        if validation is not None:
            return self._tool_rejection(
                state,
                action,
                validation,
                "validate_tool_args",
            )

        decision = self.policy.authorize(action, state_to_domain(state), spec)
        if decision.requires_approval:
            return {
                "pending_action": action_to_dict(action),
                "status": RunStatus.WAITING_APPROVAL.value,
                "route": "interrupt_for_approval",
                "stop_reason": "approval_required",
                "trace": self._append_trace(
                    state,
                    {
                        "event": "tool_approval_required",
                        "node": "tool_policy",
                        "action_id": action.action_id,
                        "tool_name": action.tool_name,
                        "status": "waiting_approval",
                    },
                ),
            }
        if not decision.allowed:
            return self._tool_rejection(
                state,
                action,
                ToolResult.failure(
                    decision.error_code or ToolErrorCode.PERMISSION_DENIED,
                    decision.reason,
                    retryable=False,
                ),
                "tool_policy",
            )
        return {"route": "execute_tool"}

    def _interrupt_for_approval(self, state: GraphState) -> GraphState:
        action = Action.parse(state["current_action"])
        decision = interrupt(
            {
                "kind": "tool_approval",
                "action_id": action.action_id,
                "tool_name": action.tool_name,
                "prompt": action.message
                or "Approval is required before this tool can execute.",
                "argument_summary": summarize_arguments(action.arguments),
            }
        )
        approved = (
            bool(decision.get("approved"))
            if isinstance(decision, dict)
            else bool(decision)
        )
        approvals = {**state.get("approvals", {}), action.action_id: approved}
        trace = self._append_trace(
            state,
            {
                "event": "approval_resolved",
                "node": "interrupt_for_approval",
                "action_id": action.action_id,
                "tool_name": action.tool_name,
                "status": "approved" if approved else "denied",
            },
        )
        if approved and action.type == ActionType.CALL_TOOL:
            return {
                "approvals": approvals,
                "pending_action": None,
                "status": RunStatus.RUNNING.value,
                "stop_reason": None,
                "route": "execute_tool",
                "trace": trace,
            }
        if approved:
            return {
                "approvals": approvals,
                "pending_action": None,
                "status": RunStatus.RUNNING.value,
                "current_action": None,
                "stop_reason": None,
                "route": "select_action",
                "trace": trace,
            }
        observation = ToolResult.failure(
            ToolErrorCode.APPROVAL_REQUIRED,
            "approval denied",
            retryable=False,
        )
        return {
            "approvals": approvals,
            "pending_action": None,
            "current_action": None,
            "status": RunStatus.RUNNING.value,
            "stop_reason": "approval_denied",
            "observations": [
                *state.get("observations", []),
                result_to_dict(observation),
            ],
            "route": "select_action",
            "trace": trace,
        }

    def _execute_tool(self, state: GraphState) -> GraphState:
        action = Action.parse(state["current_action"])
        assert action.tool_name is not None
        spec = self.tools.get(action.tool_name)
        if spec is None:
            return {
                "route": "fail",
                "stop_reason": "tool_disappeared",
            }

        cached = state.get("executed_results", {}).get(action.action_id)
        observations = list(state.get("observations", []))
        tool_call_count = int(state.get("tool_call_count", 0))
        executed_results = dict(state.get("executed_results", {}))
        trace = list(state.get("trace", []))
        if cached is not None:
            result = result_from_dict(cached)
            observations.append(cached)
            trace = self._append_trace(
                state,
                {
                    "event": "tool_call_completed",
                    "node": "execute_tool",
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "status": "ok",
                    "result_summary": summarize_result(result.result),
                    "attempt": 0,
                },
            )
        else:
            execution_args = {
                **action.arguments,
                "idempotency_key": f"{state['thread_id']}:{action.action_id}",
            }
            result = ToolResult.failure(
                ToolErrorCode.INTERNAL_ERROR,
                "tool was not executed",
                retryable=False,
            )
            for attempt in range(1, spec.max_retries + 2):
                result = spec.execute(execution_args, state_to_domain(state))
                tool_call_count += 1
                observations.append(result_to_dict(result))
                trace = self._append_trace(
                    {**state, "trace": trace},
                    {
                        "event": "tool_call_completed"
                        if result.ok
                        else "tool_call_failed",
                        "node": "execute_tool",
                        "action_id": action.action_id,
                        "tool_name": action.tool_name,
                        "attempt": attempt,
                        "argument_summary": summarize_arguments(action.arguments),
                        "result_summary": (
                            summarize_result(result.result) if result.ok else None
                        ),
                        "status": "ok" if result.ok else "failed",
                        "error_code": (
                            result.error_code.value if result.error_code else None
                        ),
                        "duration_ms": result.duration_ms,
                    },
                )
                if result.ok or not result.retryable:
                    break
            if result.ok:
                executed_results[action.action_id] = result_to_dict(result)

        return {
            "observations": observations,
            "tool_call_count": tool_call_count,
            "executed_results": executed_results,
            "current_action": None,
            "route": "observe",
            "trace": trace,
        }

    def _observe(self, state: GraphState) -> GraphState:
        if int(state.get("step_count", 0)) >= int(state.get("max_steps", 8)):
            return {"route": "fail", "stop_reason": "max_steps_exceeded"}
        return {"route": "select_action"}

    def _respond(self, state: GraphState) -> GraphState:
        action = Action.parse(state["current_action"])
        guarded = OutputGuard().guard(
            action.message,
            RiskLevel(state["risk_level"]),
        )
        return {
            "status": RunStatus.COMPLETED.value,
            "answer": guarded.text,
            "stop_reason": (
                "responded" if guarded.action == "allow" else "safety_guard_rewrite"
            ),
            "current_action": None,
            "trace": self._append_trace(
                state,
                {
                    "event": "final_guard_completed",
                    "node": "final_guard",
                    "status": "ok" if guarded.safe else "fallback",
                    "reason_code": guarded.action,
                    "signal_codes": list(guarded.signals),
                },
            ),
        }

    def _fail(self, state: GraphState) -> GraphState:
        return {
            "status": RunStatus.FAILED.value,
            "stop_reason": state.get("stop_reason") or "stopped",
            "current_action": None,
            "trace": self._append_trace(
                state,
                {
                    "event": "run_failed",
                    "node": "fail",
                    "status": "failed",
                    "error_code": (
                        state.get("stop_reason") or "stopped"
                    ).upper(),
                },
            ),
        }

    def _tool_rejection(
        self,
        state: GraphState,
        action: Action,
        result: ToolResult,
        node: str,
    ) -> GraphState:
        return {
            "observations": [
                *state.get("observations", []),
                result_to_dict(result),
            ],
            "current_action": None,
            "route": "select_action",
            "trace": self._append_trace(
                state,
                {
                    "event": "tool_call_rejected",
                    "node": node,
                    "action_id": action.action_id,
                    "tool_name": action.tool_name,
                    "status": "failed",
                    "error_code": (
                        result.error_code.value if result.error_code else None
                    ),
                },
            ),
        }

    @staticmethod
    def _append_trace(
        state: GraphState,
        event: dict[str, Any],
        risk_level: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            *state.get("trace", []),
            build_trace_event(
                event,
                run_id=state["run_id"],
                risk_level=risk_level
                or state.get("risk_level", RiskLevel.UNKNOWN.value),
            ),
        ]
