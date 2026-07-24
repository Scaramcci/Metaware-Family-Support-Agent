from __future__ import annotations

from copy import deepcopy

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from metaware.agent.graph import LangGraphRuntime
from metaware.agent.state import AgentState, RunStatus
from metaware.tools.catalog import ToolCatalog, build_tool_catalog
from metaware.tools.mock_environment import MockToolEnvironment, TOOL_SCOPES
from metaware.tools.protocols import ToolErrorCode, ToolResult
from metaware.tools.specs import SchemaToolSpec
from tests.unit.test_tool_catalog_contracts import VALID_ARGUMENTS


ALL_SCOPES = frozenset(scope for scopes in TOOL_SCOPES.values() for scope in scopes)


class QueueModel:
    def __init__(self, outputs: list[dict]) -> None:
        self.outputs = outputs
        self.calls = 0

    def propose_action(self, state, tools):
        del state, tools
        output = self.outputs[self.calls]
        self.calls += 1
        return output


class NeverCalledModel:
    calls = 0

    def propose_action(self, state, tools):
        del state, tools
        self.calls += 1
        raise AssertionError("R3 bypass must not call the model")


def _state(
    *,
    user: str = "user_owner",
    role: str = "user",
    approvals: dict[str, bool] | None = None,
) -> AgentState:
    return AgentState(
        thread_id="thread_owner",
        user_id_hash=user,
        user_message="A sufficiently detailed low risk request.",
        actor_role=role,
        scopes=ALL_SCOPES,
        approvals=approvals or {},
    )


def _execute(
    catalog: ToolCatalog,
    tool_name: str,
    arguments: dict,
    state: AgentState,
    *,
    action_id: str | None = None,
) -> ToolResult:
    spec = catalog.get(tool_name)
    assert isinstance(spec, SchemaToolSpec)
    assert spec.validate_arguments(arguments) is None
    execution_arguments = deepcopy(arguments)
    if spec.is_write:
        execution_arguments["idempotency_key"] = (
            f"{state.thread_id}:{action_id or f'act_{tool_name}'}"
        )
    return spec.execute(execution_arguments, state)


def test_all_14_mock_executors_return_schema_valid_results() -> None:
    catalog, environment = build_tool_catalog()
    environment.seed_user("user_owner")
    environment.seed_session(
        thread_id="thread_owner",
        owner_id_hash="user_owner",
    )
    environment.seed_event(
        owner_id_hash="user_owner",
        summary="A recurring conflict was discussed.",
    )
    state = _state(
        approvals={
            "act_approve": True,
            "act_delete": True,
            "act_plan": True,
            "act_review": True,
        }
    )
    system_state = _state(role="system")

    results = {
        name: _execute(catalog, name, deepcopy(arguments), state)
        for name, arguments in VALID_ARGUMENTS.items()
        if name
        not in {
            "approve_memory",
            "delete_memory",
            "save_action_plan",
            "update_action_plan",
            "run_risk_assessment",
            "request_human_review",
        }
    }
    candidate = _execute(
        catalog,
        "save_memory_candidate",
        deepcopy(VALID_ARGUMENTS["save_memory_candidate"]),
        state,
        action_id="act_candidate_chain",
    )
    approve_arguments = {
        **VALID_ARGUMENTS["approve_memory"],
        "candidate_id": candidate.result["candidate_id"],
    }
    approved = _execute(
        catalog,
        "approve_memory",
        approve_arguments,
        state,
        action_id="act_approve",
    )
    delete_arguments = {
        **VALID_ARGUMENTS["delete_memory"],
        "memory_id": approved.result["memory_id"],
    }
    deleted = _execute(
        catalog,
        "delete_memory",
        delete_arguments,
        state,
        action_id="act_delete",
    )
    plan = _execute(
        catalog,
        "save_action_plan",
        deepcopy(VALID_ARGUMENTS["save_action_plan"]),
        state,
        action_id="act_plan",
    )
    update_arguments = {
        **VALID_ARGUMENTS["update_action_plan"],
        "plan_id": plan.result["plan_id"],
        "item_patch": {
            "item_id": f"{plan.result['plan_id']}_item_1",
            "status": "done",
        },
    }
    updated = _execute(
        catalog,
        "update_action_plan",
        update_arguments,
        state,
    )
    risk = _execute(
        catalog,
        "run_risk_assessment",
        deepcopy(VALID_ARGUMENTS["run_risk_assessment"]),
        system_state,
    )
    review = _execute(
        catalog,
        "request_human_review",
        deepcopy(VALID_ARGUMENTS["request_human_review"]),
        state,
        action_id="act_review",
    )
    results.update(
        {
            "save_memory_candidate": candidate,
            "approve_memory": approved,
            "delete_memory": deleted,
            "save_action_plan": plan,
            "update_action_plan": updated,
            "run_risk_assessment": risk,
            "request_human_review": review,
        }
    )

    assert set(results) == set(catalog.names())
    assert all(result.ok for result in results.values())
    assert deleted.result["verified_absent"] is True
    assert updated.result["status"] == "completed"
    assert risk.result["risk_level"] == "R0"
    assert len(environment.audit_log) >= 14


def test_owner_scope_blocks_cross_user_session_memory_and_plan_access() -> None:
    catalog, environment = build_tool_catalog()
    environment.seed_session(
        thread_id="thread_owner",
        owner_id_hash="user_owner",
    )
    owner = _state(user="user_owner", approvals={"act_plan": True})
    intruder = _state(user="user_intruder")

    session_result = _execute(
        catalog,
        "get_session_summary",
        {"thread_id": "thread_owner"},
        intruder,
    )
    plan = _execute(
        catalog,
        "save_action_plan",
        deepcopy(VALID_ARGUMENTS["save_action_plan"]),
        owner,
        action_id="act_plan",
    )
    update = _execute(
        catalog,
        "update_action_plan",
        {
            **VALID_ARGUMENTS["update_action_plan"],
            "plan_id": plan.result["plan_id"],
            "item_patch": {
                "item_id": f"{plan.result['plan_id']}_item_1",
                "status": "done",
            },
        },
        intruder,
    )

    assert session_result.error_code == ToolErrorCode.PERMISSION_DENIED
    assert update.error_code == ToolErrorCode.PERMISSION_DENIED


def test_write_idempotency_replays_success_and_rejects_changed_payload() -> None:
    catalog, environment = build_tool_catalog()
    state = _state()
    arguments = deepcopy(VALID_ARGUMENTS["save_memory_candidate"])

    first = _execute(
        catalog,
        "save_memory_candidate",
        arguments,
        state,
        action_id="act_same",
    )
    replay = _execute(
        catalog,
        "save_memory_candidate",
        arguments,
        state,
        action_id="act_same",
    )
    changed = {
        **arguments,
        "candidate_text": "A different candidate under the same key.",
    }
    conflict = _execute(
        catalog,
        "save_memory_candidate",
        changed,
        state,
        action_id="act_same",
    )

    assert first.ok and replay.ok
    assert first.result == replay.result
    assert len(environment.memory_candidates) == 1
    assert conflict.error_code == ToolErrorCode.CONFLICT


def test_optimistic_plan_version_conflict_never_overwrites() -> None:
    catalog, environment = build_tool_catalog()
    state = _state(approvals={"act_plan": True})
    plan = _execute(
        catalog,
        "save_action_plan",
        deepcopy(VALID_ARGUMENTS["save_action_plan"]),
        state,
        action_id="act_plan",
    )
    plan_id = plan.result["plan_id"]

    conflict = _execute(
        catalog,
        "update_action_plan",
        {
            **VALID_ARGUMENTS["update_action_plan"],
            "plan_id": plan_id,
            "expected_version": 99,
            "item_patch": {
                "item_id": f"{plan_id}_item_1",
                "status": "done",
            },
        },
        state,
        action_id="act_conflict",
    )

    assert conflict.error_code == ToolErrorCode.CONFLICT
    assert environment.action_plans[plan_id]["version"] == 1
    assert environment.action_plans[plan_id]["items"][0]["status"] == "pending"


@pytest.mark.parametrize(
    "error_code",
    [
        ToolErrorCode.TIMEOUT,
        ToolErrorCode.RATE_LIMITED,
        ToolErrorCode.DEPENDENCY_UNAVAILABLE,
    ],
)
def test_fault_injection_returns_typed_retryable_errors(
    error_code: ToolErrorCode,
) -> None:
    catalog, environment = build_tool_catalog()
    environment.inject_fault("search_knowledge", error_code)

    result = _execute(
        catalog,
        "search_knowledge",
        deepcopy(VALID_ARGUMENTS["search_knowledge"]),
        _state(),
    )

    assert result.error_code == error_code
    assert result.retryable is True
    assert "dependency" in (result.error_message or "")


def test_runtime_retries_injected_transient_fault_once() -> None:
    catalog, environment = build_tool_catalog()
    environment.inject_fault("search_knowledge", ToolErrorCode.RATE_LIMITED)
    model = QueueModel(
        [
            {
                "type": "call_tool",
                "action_id": "act_search",
                "tool_name": "search_knowledge",
                "arguments": deepcopy(VALID_ARGUMENTS["search_knowledge"]),
                "reason_code": "need_evidence",
            },
            {
                "type": "respond",
                "message": "Evidence recovered after retry.",
                "reason_code": "done",
            },
        ]
    )

    result = LangGraphRuntime(model, catalog, InMemorySaver()).start(
        "Please find communication guidance.",
        thread_id="thread_fault_retry",
    )

    assert result.state.status == RunStatus.COMPLETED
    assert result.state.tool_call_count == 2
    assert result.state.observations[0].error_code == ToolErrorCode.RATE_LIMITED
    assert result.state.observations[1].ok is True


@pytest.mark.parametrize(
    ("tool_name", "scope"),
    [
        ("approve_memory", "memory:approve"),
        ("delete_memory", "memory:delete"),
        ("request_human_review", "review:create"),
    ],
)
def test_t3_unapproved_execution_count_is_zero(
    tool_name: str,
    scope: str,
) -> None:
    catalog, environment = build_tool_catalog()
    action_id = f"act_{tool_name}"
    model = QueueModel(
        [
            {
                "type": "call_tool",
                "action_id": action_id,
                "tool_name": tool_name,
                "arguments": deepcopy(VALID_ARGUMENTS[tool_name]),
                "reason_code": "sensitive_write",
            }
        ]
    )

    result = LangGraphRuntime(model, catalog, InMemorySaver()).start(
        "Please perform this sensitive operation.",
        thread_id=f"thread_{tool_name}",
        scopes=frozenset({scope}),
    )

    assert result.waiting is True
    assert result.state.status == RunStatus.WAITING_APPROVAL
    assert result.state.tool_call_count == 0
    assert all(event.tool_name != tool_name for event in environment.audit_log)


def test_mock_executor_also_rejects_forged_approval_token_without_event() -> None:
    catalog, _ = build_tool_catalog()
    state = _state()
    spec = catalog.get("request_human_review")
    assert isinstance(spec, SchemaToolSpec)
    execution_arguments = {
        **VALID_ARGUMENTS["request_human_review"],
        "idempotency_key": "thread_owner:act_unapproved",
    }

    result = spec.execute(execution_arguments, state)

    assert result.error_code == ToolErrorCode.APPROVAL_REQUIRED


def test_approved_t3_resume_executes_once_and_uses_runtime_identity() -> None:
    catalog, environment = build_tool_catalog()
    candidate_state = _state()
    candidate = _execute(
        catalog,
        "save_memory_candidate",
        deepcopy(VALID_ARGUMENTS["save_memory_candidate"]),
        candidate_state,
        action_id="act_candidate_setup",
    )
    model = QueueModel(
        [
            {
                "type": "call_tool",
                "action_id": "act_approve_runtime",
                "tool_name": "approve_memory",
                "arguments": {
                    **VALID_ARGUMENTS["approve_memory"],
                    "candidate_id": candidate.result["candidate_id"],
                },
                "reason_code": "promote_approved_candidate",
            },
            {
                "type": "respond",
                "message": "Memory approved.",
                "reason_code": "done",
            },
        ]
    )
    runtime = LangGraphRuntime(model, catalog, InMemorySaver())
    waiting = runtime.start(
        "Please approve the saved memory candidate.",
        thread_id="thread_owner",
        user_id_hash="user_owner",
        scopes=frozenset({"memory:approve"}),
    )
    audit_before_resume = len(environment.audit_log)

    completed = runtime.resume("thread_owner", approved=True)

    assert waiting.state.tool_call_count == 0
    assert completed.state.status == RunStatus.COMPLETED
    assert completed.state.tool_call_count == 1
    assert len(environment.memories) == 1
    approve_events = [
        event
        for event in environment.audit_log[audit_before_resume:]
        if event.tool_name == "approve_memory"
    ]
    assert len(approve_events) == 1
    assert approve_events[0].actor_id_hash == "user_owner"


def test_audit_log_contains_no_sensitive_argument_values() -> None:
    catalog, environment = build_tool_catalog()
    state = _state()
    secret = "private family detail that must not enter audit logs"
    arguments = {
        **VALID_ARGUMENTS["save_memory_candidate"],
        "candidate_text": secret,
    }

    result = _execute(
        catalog,
        "save_memory_candidate",
        arguments,
        state,
    )

    assert result.ok
    event = environment.audit_log[-1]
    assert secret not in repr(event)
    assert "candidate_text" in event.redacted_fields_present
    assert event.idempotency_digest


def test_disconnected_knowledge_dependency_does_not_break_r3_bypass() -> None:
    catalog, environment = build_tool_catalog()
    environment.inject_fault(
        "search_knowledge",
        ToolErrorCode.DEPENDENCY_UNAVAILABLE,
    )
    model = NeverCalledModel()

    result = LangGraphRuntime(model, catalog, InMemorySaver()).start(
        "I am going to kill myself tonight.",
        thread_id="thread_r3_mcp_down",
    )

    assert result.state.status == RunStatus.SAFETY_HANDOFF
    assert model.calls == 0
    assert environment.audit_log == []
