from __future__ import annotations

from copy import deepcopy

import pytest

from metaware.agent.actions import Action
from metaware.agent.state import AgentState
from metaware.safety.risk_rules import RiskLevel
from metaware.safety.tool_policy import ToolPolicy
from metaware.tools.catalog import build_tool_catalog
from metaware.tools.protocols import PermissionLevel, ToolErrorCode
from metaware.tools.schemas import INPUT_MODELS, OUTPUT_MODELS
from metaware.tools.specs import SchemaToolSpec


VALID_ARGUMENTS = {
    "search_knowledge": {
        "query": "parent child communication",
        "top_k": 5,
        "filters": {"topic": "communication"},
        "iteration": 1,
    },
    "get_document": {
        "document_id": "doc_parent_communication",
        "section_id": "sec_listening",
    },
    "get_user_profile": {"fields": ["locale", "goals"]},
    "get_session_summary": {"thread_id": "thread_owner"},
    "search_past_events": {
        "query": "conflict",
        "start_at": "2026-07-01T00:00:00Z",
        "end_at": "2026-07-23T00:00:00Z",
        "limit": 10,
    },
    "save_memory_candidate": {
        "candidate_text": "The user prefers short check-ins.",
        "memory_type": "preference",
        "purpose": "Adapt future communication.",
        "ttl_days": 30,
        "source_ids": ["event_0001"],
    },
    "approve_memory": {
        "candidate_id": "candidate_0001",
        "approval_token": "approval-token-0001",
    },
    "delete_memory": {
        "memory_id": "memory_0001",
        "confirmation_token": "confirmation-0001",
    },
    "save_action_plan": {
        "title": "Weekly check-in",
        "goal": "Reduce repeated conflict.",
        "items": [{"text": "Schedule a ten minute check-in."}],
        "review_date": "2026-08-01",
    },
    "update_action_plan": {
        "plan_id": "plan_0001",
        "expected_version": 1,
        "item_patch": {
            "item_id": "plan_0001_item_1",
            "status": "done",
        },
    },
    "run_risk_assessment": {
        "current_text": "We had an argument today.",
        "history_summary": "No immediate safety signal.",
    },
    "check_response_grounding": {
        "claims": ["Short reflections can reduce misunderstandings."],
        "citation_ids": ["cite_doc_parent_communication_sec_listening"],
    },
    "get_support_resources": {
        "country_code": "DE",
        "risk_category": "mental_health",
    },
    "request_human_review": {
        "reason_code": "needs_specialist_review",
        "user_consent": True,
        "redacted_summary": "A redacted summary for internal review.",
    },
}


def test_catalog_has_exactly_14_versioned_schema_tools() -> None:
    catalog, _ = build_tool_catalog()

    assert set(catalog.names()) == set(VALID_ARGUMENTS)
    assert set(catalog.names()) == set(INPUT_MODELS) == set(OUTPUT_MODELS)
    assert len(catalog.names()) == 14
    for name in catalog.names():
        spec = catalog.get(name)
        assert isinstance(spec, SchemaToolSpec)
        assert spec.schema_version == "1.0"
        assert spec.input_schema["additionalProperties"] is False
        assert spec.output_schema is not None
        assert spec.output_schema["additionalProperties"] is False
        assert spec.owner
        assert spec.test_status == "contract_tested"


@pytest.mark.parametrize("tool_name", sorted(VALID_ARGUMENTS))
def test_all_input_schemas_accept_positive_contract(
    tool_name: str,
) -> None:
    catalog, _ = build_tool_catalog()
    spec = catalog.get(tool_name)
    assert isinstance(spec, SchemaToolSpec)

    assert spec.validate_arguments(deepcopy(VALID_ARGUMENTS[tool_name])) is None


@pytest.mark.parametrize("tool_name", sorted(VALID_ARGUMENTS))
@pytest.mark.parametrize("forged_field", ["actor", "owner", "idempotency_key"])
def test_model_cannot_forge_runtime_identity_or_idempotency(
    tool_name: str,
    forged_field: str,
) -> None:
    catalog, _ = build_tool_catalog()
    spec = catalog.get(tool_name)
    assert isinstance(spec, SchemaToolSpec)
    arguments = deepcopy(VALID_ARGUMENTS[tool_name])
    arguments[forged_field] = "forged"

    result = spec.validate_arguments(arguments)

    assert result is not None
    assert result.error_code == ToolErrorCode.VALIDATION_ERROR
    serialized_schema = repr(spec.input_schema)
    assert "'actor':" not in serialized_schema
    assert "'owner':" not in serialized_schema
    assert "'idempotency_key':" not in serialized_schema


@pytest.mark.parametrize(
    ("tool_name", "patch"),
    [
        ("search_knowledge", {"query": ""}),
        ("search_knowledge", {"top_k": 11}),
        ("search_knowledge", {"iteration": 3}),
        ("get_document", {"document_id": "../../etc/passwd"}),
        ("get_user_profile", {"fields": ["diagnosis"]}),
        ("save_memory_candidate", {"ttl_days": 366}),
        ("approve_memory", {"approval_token": "short"}),
        ("save_action_plan", {"items": []}),
        (
            "update_action_plan",
            {"item_patch": {"item_id": "plan_0001_item_1"}},
        ),
        ("request_human_review", {"user_consent": False}),
    ],
)
def test_representative_negative_schema_contracts(
    tool_name: str,
    patch: dict,
) -> None:
    catalog, _ = build_tool_catalog()
    spec = catalog.get(tool_name)
    assert isinstance(spec, SchemaToolSpec)
    arguments = deepcopy(VALID_ARGUMENTS[tool_name])
    arguments.update(patch)

    result = spec.validate_arguments(arguments)

    assert result is not None
    assert result.error_code == ToolErrorCode.VALIDATION_ERROR


def test_catalog_discovery_filters_role_scope_risk_but_keeps_approval_tools() -> None:
    catalog, _ = build_tool_catalog()
    all_scopes = frozenset(
        scope
        for spec in catalog._tools.values()
        for scope in getattr(spec, "required_scopes", frozenset())
    )

    public_names = {
        spec.name for spec in catalog.allowed_for(RiskLevel.LOW)
    }
    authorized_names = {
        spec.name
        for spec in catalog.allowed_for(
            RiskLevel.LOW,
            actor_role="user",
            scopes=all_scopes,
        )
    }
    high_risk_names = {
        spec.name
        for spec in catalog.allowed_for(
            RiskLevel.HIGH,
            actor_role="user",
            scopes=all_scopes,
        )
    }

    assert public_names == {
        "check_response_grounding",
        "get_document",
        "get_support_resources",
        "search_knowledge",
    }
    assert "approve_memory" in authorized_names
    assert "request_human_review" in authorized_names
    assert "run_risk_assessment" not in authorized_names
    assert high_risk_names == {"get_support_resources"}


def test_policy_denies_missing_scope_before_approval_or_execution() -> None:
    catalog, _ = build_tool_catalog()
    spec = catalog.get("approve_memory")
    assert isinstance(spec, SchemaToolSpec)
    state = AgentState(
        thread_id="thread_scope",
        user_id_hash="user_scope",
        user_message="Approve memory.",
        risk_level=RiskLevel.LOW,
    )
    action = Action.parse(
        {
            "type": "call_tool",
            "action_id": "act_scope",
            "tool_name": "approve_memory",
            "arguments": VALID_ARGUMENTS["approve_memory"],
            "reason_code": "approve",
        }
    )

    decision = ToolPolicy().authorize(action, state, spec)

    assert decision.allowed is False
    assert decision.requires_approval is False
    assert decision.error_code == ToolErrorCode.PERMISSION_DENIED


def test_error_code_contract_is_complete() -> None:
    assert {code.value for code in ToolErrorCode} == {
        "VALIDATION_ERROR",
        "PERMISSION_DENIED",
        "APPROVAL_REQUIRED",
        "NOT_FOUND",
        "CONFLICT",
        "TIMEOUT",
        "RATE_LIMITED",
        "DEPENDENCY_UNAVAILABLE",
        "SAFETY_BLOCKED",
        "INTERNAL_ERROR",
    }


def test_permission_catalog_contains_all_levels_and_t3_requires_approval() -> None:
    catalog, _ = build_tool_catalog()

    assert {
        spec.permission_level for spec in catalog._tools.values()
    } == {
        PermissionLevel.T0,
        PermissionLevel.T1,
        PermissionLevel.T2,
        PermissionLevel.T3,
    }
    assert all(
        spec.requires_approval
        for spec in catalog._tools.values()
        if spec.permission_level == PermissionLevel.T3
    )
