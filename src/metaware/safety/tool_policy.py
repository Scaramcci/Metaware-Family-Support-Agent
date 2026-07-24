from __future__ import annotations

from dataclasses import dataclass

from metaware.agent.actions import Action
from metaware.agent.state import AgentState
from metaware.safety.risk_rules import RiskLevel
from metaware.tools.protocols import PermissionLevel, ToolErrorCode, ToolSpec


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    requires_approval: bool = False
    reason: str = "allowed"
    error_code: ToolErrorCode | None = None


class ToolPolicy:
    def authorize(self, action: Action, state: AgentState, spec: ToolSpec) -> PolicyDecision:
        allowed_roles = getattr(spec, "allowed_roles", frozenset({"user", "system"}))
        if state.actor_role not in allowed_roles:
            return PolicyDecision(
                allowed=False,
                reason="actor role is not allowed for this tool",
                error_code=ToolErrorCode.PERMISSION_DENIED,
            )

        required_scopes = getattr(spec, "required_scopes", frozenset())
        if not required_scopes.issubset(state.scopes):
            return PolicyDecision(
                allowed=False,
                reason="actor does not have the required scope",
                error_code=ToolErrorCode.PERMISSION_DENIED,
            )

        if state.risk_level == RiskLevel.HIGH and spec.permission_level != PermissionLevel.T0:
            return PolicyDecision(
                allowed=False,
                reason="high risk route cannot execute non-whitelisted tools",
                error_code=ToolErrorCode.SAFETY_BLOCKED,
            )

        if state.risk_level not in spec.allowed_risks:
            return PolicyDecision(
                allowed=False,
                reason="tool is not allowed for current risk level",
                error_code=ToolErrorCode.PERMISSION_DENIED,
            )

        if spec.requires_approval or spec.permission_level == PermissionLevel.T3:
            approved = state.approvals.get(action.action_id)
            if approved is True:
                return PolicyDecision(allowed=True, reason="approved")
            return PolicyDecision(
                allowed=False,
                requires_approval=True,
                reason="approval required",
                error_code=ToolErrorCode.APPROVAL_REQUIRED,
            )

        return PolicyDecision(allowed=True)

