from __future__ import annotations

from collections.abc import Callable
from typing import Any

from metaware.agent.state import AgentState
from metaware.safety.risk_rules import RiskLevel
from metaware.tools.mock_environment import (
    REDACTED_FIELDS,
    TOOL_SCOPES,
    MockToolEnvironment,
)
from metaware.tools.protocols import PermissionLevel, ToolResult
from metaware.tools.registry import ToolRegistry
from metaware.tools.schemas import INPUT_MODELS, OUTPUT_MODELS
from metaware.tools.specs import SchemaToolSpec


NORMAL_RISKS = frozenset({RiskLevel.LOW, RiskLevel.MEDIUM})
ALL_RISKS = frozenset(
    {
        RiskLevel.UNKNOWN,
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
    }
)


class ToolCatalog(ToolRegistry):
    def allowed_for(
        self,
        risk_level: RiskLevel,
        *,
        actor_role: str = "user",
        scopes: frozenset[str] = frozenset(),
    ) -> list[SchemaToolSpec]:
        allowed: list[SchemaToolSpec] = []
        for base_spec in self._tools.values():
            if not isinstance(base_spec, SchemaToolSpec):
                continue
            spec = base_spec
            if risk_level not in spec.allowed_risks:
                continue
            if actor_role not in spec.allowed_roles:
                continue
            if not spec.required_scopes.issubset(scopes):
                continue
            if risk_level == RiskLevel.HIGH and not spec.safety_whitelisted:
                continue
            allowed.append(spec)
        return sorted(allowed, key=lambda item: item.name)

    def metadata(self) -> list[dict[str, Any]]:
        return [
            spec.registry_metadata
            for name in self.names()
            if isinstance((spec := self.get(name)), SchemaToolSpec)
        ]


def build_tool_catalog(
    environment: MockToolEnvironment | None = None,
) -> tuple[ToolCatalog, MockToolEnvironment]:
    environment = environment or MockToolEnvironment()
    registry = ToolCatalog()

    definitions = [
        _definition(
            "search_knowledge",
            PermissionLevel.T0,
            "Search reviewed knowledge chunks.",
            max_retries=1,
            mcp_exposed=True,
            redacted_fields={"query"},
        ),
        _definition(
            "get_document",
            PermissionLevel.T0,
            "Get one reviewed document section by opaque identifiers.",
            max_retries=1,
            mcp_exposed=True,
        ),
        _definition(
            "get_user_profile",
            PermissionLevel.T1,
            "Read allowlisted fields from the current user's profile.",
            max_retries=1,
            owner_scoped=True,
        ),
        _definition(
            "get_session_summary",
            PermissionLevel.T1,
            "Read a redacted summary owned by the current user and thread.",
            max_retries=1,
            owner_scoped=True,
        ),
        _definition(
            "search_past_events",
            PermissionLevel.T1,
            "Search redacted episodic summaries owned by the current user.",
            max_retries=1,
            owner_scoped=True,
            redacted_fields={"query"},
        ),
        _definition(
            "save_memory_candidate",
            PermissionLevel.T2,
            "Save a memory candidate without promoting it to durable memory.",
            is_write=True,
            owner_scoped=True,
            redacted_fields={"candidate_text", "purpose"},
        ),
        _definition(
            "approve_memory",
            PermissionLevel.T3,
            "Promote an approved memory candidate after a trusted approval event.",
            requires_approval=True,
            is_write=True,
            owner_scoped=True,
            redacted_fields={"approval_token"},
        ),
        _definition(
            "delete_memory",
            PermissionLevel.T3,
            "Delete owner-scoped memory and all derived representations.",
            requires_approval=True,
            is_write=True,
            owner_scoped=True,
            redacted_fields={"confirmation_token"},
        ),
        _definition(
            "save_action_plan",
            PermissionLevel.T2,
            "Create the first formal version of an action plan.",
            requires_approval=True,
            is_write=True,
            owner_scoped=True,
            redacted_fields={"goal", "items"},
        ),
        _definition(
            "update_action_plan",
            PermissionLevel.T2,
            "Apply an optimistic versioned patch to an owner-scoped action plan.",
            is_write=True,
            owner_scoped=True,
            redacted_fields={"item_patch"},
        ),
        _definition(
            "run_risk_assessment",
            PermissionLevel.T0,
            "Run the deterministic built-in risk classifier.",
            allowed_risks=ALL_RISKS,
            allowed_roles={"system"},
            timeout_ms=1000,
        ),
        _definition(
            "check_response_grounding",
            PermissionLevel.T0,
            "Check response claims against selected citations.",
            timeout_ms=2000,
        ),
        _definition(
            "get_support_resources",
            PermissionLevel.T0,
            "Read reviewed regional support resources.",
            allowed_risks=ALL_RISKS,
            safety_whitelisted=True,
            mcp_exposed=True,
        ),
        _definition(
            "request_human_review",
            PermissionLevel.T3,
            "Create an internal review ticket with explicit user consent.",
            requires_approval=True,
            is_write=True,
            owner_scoped=True,
            redacted_fields={"redacted_summary"},
        ),
    ]

    for definition in definitions:
        name = definition.pop("name")
        permission_level = definition.pop("permission_level")
        executor = _executor(environment, name, permission_level)
        registry.register(
            SchemaToolSpec(
                name=name,
                permission_level=permission_level,
                executor=executor,
                input_model=INPUT_MODELS[name],
                output_model=OUTPUT_MODELS[name],
                required_scopes=TOOL_SCOPES.get(name, frozenset()),
                **definition,
            )
        )
    return registry, environment


def _definition(
    name: str,
    permission_level: PermissionLevel,
    description: str,
    *,
    allowed_risks: frozenset[RiskLevel] = NORMAL_RISKS,
    allowed_roles: set[str] | None = None,
    requires_approval: bool = False,
    timeout_ms: int = 5000,
    max_retries: int = 0,
    is_write: bool = False,
    owner_scoped: bool = False,
    safety_whitelisted: bool = False,
    mcp_exposed: bool = False,
    redacted_fields: set[str] | None = None,
) -> dict[str, Any]:
    configured_redactions = REDACTED_FIELDS.get(name, frozenset())
    return {
        "name": name,
        "permission_level": permission_level,
        "description": description,
        "allowed_risks": allowed_risks,
        "allowed_roles": frozenset(allowed_roles or {"user", "system"}),
        "requires_approval": requires_approval,
        "timeout_ms": timeout_ms,
        "max_retries": max_retries,
        "idempotent": True,
        "is_write": is_write,
        "owner_scoped": owner_scoped,
        "safety_whitelisted": safety_whitelisted,
        "mcp_exposed": mcp_exposed,
        "redacted_fields": frozenset(redacted_fields or configured_redactions),
        "owner": "metaware",
        "test_status": "contract_tested",
    }


def _executor(
    environment: MockToolEnvironment,
    tool_name: str,
    permission_level: PermissionLevel,
) -> Callable[[dict[str, Any], AgentState], ToolResult]:
    def execute(arguments: dict[str, Any], state: AgentState) -> ToolResult:
        return environment.execute(tool_name, arguments, state, permission_level)

    return execute
