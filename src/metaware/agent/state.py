from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4

from metaware.agent.actions import Action
from metaware.observability.events import build_trace_event
from metaware.safety.risk_rules import RiskLevel, RiskSignal
from metaware.tools.protocols import ToolResult


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    WAITING_USER = "waiting_user"
    WAITING_APPROVAL = "waiting_approval"
    SAFETY_HANDOFF = "safety_handoff"
    FAILED = "failed"


@dataclass
class PendingApproval:
    action: Action
    prompt: str


@dataclass
class AgentState:
    thread_id: str
    user_id_hash: str
    user_message: str
    actor_role: str = "user"
    scopes: frozenset[str] = field(default_factory=frozenset)
    run_id: str = field(default_factory=lambda: f"run_{uuid4().hex}")
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    risk_signals: list[RiskSignal] = field(default_factory=list)
    status: RunStatus = RunStatus.RUNNING
    max_steps: int = 8
    step_count: int = 0
    tool_call_count: int = 0
    actions: list[Action] = field(default_factory=list)
    observations: list[ToolResult] = field(default_factory=list)
    answer: str | None = None
    stop_reason: str | None = None
    pending_approval: PendingApproval | None = None
    approvals: dict[str, bool] = field(default_factory=dict)
    last_action_fingerprint: str | None = None
    repeated_action_count: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)

    def record_action(self, action: Action) -> None:
        fingerprint = action.fingerprint()
        if fingerprint == self.last_action_fingerprint:
            self.repeated_action_count += 1
        else:
            self.last_action_fingerprint = fingerprint
            self.repeated_action_count = 1
        self.actions.append(action)

    def record_observation(
        self,
        observation: ToolResult,
        *,
        count_as_tool_call: bool = False,
    ) -> None:
        self.observations.append(observation)
        if count_as_tool_call:
            self.tool_call_count += 1

    def add_trace(self, event: dict[str, Any]) -> None:
        self.trace.append(
            build_trace_event(
                event,
                run_id=self.run_id,
                risk_level=self.risk_level.value,
            )
        )

