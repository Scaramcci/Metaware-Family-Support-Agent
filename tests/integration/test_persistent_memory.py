from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from metaware.agent.state import AgentState
from metaware.memory import MemoryStoreError, PersistentMemoryEnvironment
from metaware.tools.catalog import build_tool_catalog
from metaware.tools.mock_environment import TOOL_SCOPES
from metaware.tools.protocols import ToolErrorCode, ToolResult
from metaware.tools.specs import SchemaToolSpec


ALL_SCOPES = frozenset(scope for values in TOOL_SCOPES.values() for scope in values)
APPROVAL_TOKEN = "trusted-approval-token-0001"
CONFIRMATION_TOKEN = "trusted-confirm-token-0001"


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 7, 23, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **kwargs: int) -> None:
        self.value += timedelta(**kwargs)


def _state(
    *,
    user: str = "user_owner",
    approvals: dict[str, bool] | None = None,
) -> AgentState:
    return AgentState(
        thread_id="thread_owner",
        user_id_hash=user,
        user_message="A low-risk memory operation.",
        scopes=ALL_SCOPES,
        approvals=approvals or {},
    )


def _execute(
    environment: PersistentMemoryEnvironment,
    tool_name: str,
    arguments: dict,
    *,
    state: AgentState | None = None,
    action_id: str,
) -> ToolResult:
    catalog, returned = build_tool_catalog(environment)
    assert returned is environment
    spec = catalog.get(tool_name)
    assert isinstance(spec, SchemaToolSpec)
    payload = deepcopy(arguments)
    if spec.is_write:
        payload["idempotency_key"] = f"thread_owner:{action_id}"
    return spec.execute(payload, state or _state())


def _candidate_arguments(
    text: str = "The family prefers a five-minute transition warning.",
    *,
    memory_type: str = "preference",
    purpose: str = "personalize transition suggestions",
    ttl_days: int = 30,
) -> dict:
    return {
        "candidate_text": text,
        "memory_type": memory_type,
        "purpose": purpose,
        "ttl_days": ttl_days,
        "source_ids": ["message_0001"],
    }


def _approve(
    environment: PersistentMemoryEnvironment,
    candidate_id: str,
    *,
    action_id: str = "act_approve",
    user: str = "user_owner",
) -> ToolResult:
    return _execute(
        environment,
        "approve_memory",
        {
            "candidate_id": candidate_id,
            "approval_token": APPROVAL_TOKEN,
        },
        state=_state(user=user, approvals={action_id: True}),
        action_id=action_id,
    )


def test_candidate_is_not_retrievable_and_unapproved_promotion_writes_nothing(
    tmp_path: Path,
) -> None:
    environment = PersistentMemoryEnvironment(tmp_path / "memory.sqlite3")
    candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments(),
        action_id="act_candidate",
    )

    unapproved = _execute(
        environment,
        "approve_memory",
        {
            "candidate_id": candidate.result["candidate_id"],
            "approval_token": APPROVAL_TOKEN,
        },
        action_id="act_unapproved",
    )

    assert candidate.ok
    assert environment.store.search_memories("user_owner", "transition") == []
    assert unapproved.error_code == ToolErrorCode.APPROVAL_REQUIRED
    assert environment.store.audit_events() == []
    environment.close()


def test_approved_memory_survives_restart_and_replay_is_exactly_once(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.sqlite3"
    first_environment = PersistentMemoryEnvironment(path)
    arguments = _candidate_arguments()
    candidate = _execute(
        first_environment,
        "save_memory_candidate",
        arguments,
        action_id="act_candidate",
    )
    approved = _approve(first_environment, candidate.result["candidate_id"])
    memory_id = approved.result["memory_id"]
    first_environment.close()

    second_environment = PersistentMemoryEnvironment(path)
    replayed_candidate = _execute(
        second_environment,
        "save_memory_candidate",
        arguments,
        action_id="act_candidate",
    )
    replayed_approval = _approve(
        second_environment,
        candidate.result["candidate_id"],
    )

    assert replayed_candidate.result == candidate.result
    assert replayed_approval.result == approved.result
    assert [
        item["memory_id"]
        for item in second_environment.store.search_memories(
            "user_owner",
            "transition",
        )
    ] == [memory_id]
    second_environment.close()


def test_cross_owner_candidate_memory_session_and_plan_access_is_denied(
    tmp_path: Path,
) -> None:
    environment = PersistentMemoryEnvironment(tmp_path / "memory.sqlite3")
    environment.seed_session(
        thread_id="thread_private",
        owner_id_hash="user_owner",
    )
    candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments(),
        action_id="act_candidate",
    )
    intruder_approval = _approve(
        environment,
        candidate.result["candidate_id"],
        action_id="act_intruder_approve",
        user="user_intruder",
    )
    session = _execute(
        environment,
        "get_session_summary",
        {"thread_id": "thread_private"},
        state=_state(user="user_intruder"),
        action_id="unused",
    )

    plan = _execute(
        environment,
        "save_action_plan",
        {
            "title": "Calm routine",
            "goal": "Use a predictable transition.",
            "items": [{"text": "Give a warning.", "status": "pending"}],
            "review_date": "2026-08-01",
        },
        state=_state(approvals={"act_plan": True}),
        action_id="act_plan",
    )
    with pytest.raises(MemoryStoreError) as plan_error:
        environment.store.get_action_plan(
            "user_intruder",
            plan.result["plan_id"],
        )

    assert intruder_approval.error_code == ToolErrorCode.PERMISSION_DENIED
    assert session.error_code == ToolErrorCode.PERMISSION_DENIED
    assert plan_error.value.code == ToolErrorCode.PERMISSION_DENIED
    assert environment.store.search_memories("user_intruder", "transition") == []
    environment.close()


def test_delete_removes_primary_visibility_vector_cache_and_summary(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.sqlite3"
    environment = PersistentMemoryEnvironment(path)
    candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments(),
        action_id="act_candidate",
    )
    approved = _approve(environment, candidate.result["candidate_id"])
    memory_id = approved.result["memory_id"]

    deleted = _execute(
        environment,
        "delete_memory",
        {
            "memory_id": memory_id,
            "confirmation_token": CONFIRMATION_TOKEN,
        },
        state=_state(approvals={"act_delete": True}),
        action_id="act_delete",
    )

    assert deleted.ok
    assert deleted.result["verified_absent"] is True
    assert environment.store.representation_counts(memory_id) == {
        "primary_visible": 0,
        "vector": 0,
        "cache": 0,
        "derived_summary": 0,
    }
    assert environment.store.search_memories("user_owner", "transition") == []
    environment.close()

    reopened = PersistentMemoryEnvironment(path)
    assert reopened.store.representation_counts(memory_id) == {
        "primary_visible": 0,
        "vector": 0,
        "cache": 0,
        "derived_summary": 0,
    }
    replay = _execute(
        reopened,
        "delete_memory",
        {
            "memory_id": memory_id,
            "confirmation_token": CONFIRMATION_TOKEN,
        },
        state=_state(approvals={"act_delete": True}),
        action_id="act_delete",
    )
    assert replay.result == deleted.result
    reopened.close()


def test_expiration_hides_memory_and_session_and_purges_representations(
    tmp_path: Path,
) -> None:
    clock = MutableClock()
    environment = PersistentMemoryEnvironment(
        tmp_path / "memory.sqlite3",
        clock=clock,
    )
    environment.seed_session(
        thread_id="thread_short",
        owner_id_hash="user_owner",
        ttl_days=1,
    )
    candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments(ttl_days=1),
        action_id="act_candidate",
    )
    approved = _approve(environment, candidate.result["candidate_id"])
    memory_id = approved.result["memory_id"]

    clock.advance(days=2)
    expired = environment.store.run_expiration()
    session = _execute(
        environment,
        "get_session_summary",
        {"thread_id": "thread_short"},
        action_id="unused",
    )

    assert expired == {"memories_expired": 1, "sessions_expired": 1}
    assert environment.store.search_memories("user_owner", "transition") == []
    assert environment.store.representation_counts(memory_id) == {
        "primary_visible": 0,
        "vector": 0,
        "cache": 0,
        "derived_summary": 0,
    }
    assert session.error_code == ToolErrorCode.NOT_FOUND
    environment.close()


def test_conflict_requires_new_approval_and_supersedes_old_version(
    tmp_path: Path,
) -> None:
    environment = PersistentMemoryEnvironment(tmp_path / "memory.sqlite3")
    first_candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments("Use a five-minute warning."),
        action_id="act_candidate_1",
    )
    first = _approve(
        environment,
        first_candidate.result["candidate_id"],
        action_id="act_approve_1",
    )
    second_candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments("Use a ten-minute warning."),
        action_id="act_candidate_2",
    )

    assert second_candidate.result["conflict"] is True
    assert all(
        item["content"] != "Use a ten-minute warning."
        for item in environment.store.search_memories("user_owner", "ten-minute")
    )

    second = _approve(
        environment,
        second_candidate.result["candidate_id"],
        action_id="act_approve_2",
    )
    active = environment.store.search_memories("user_owner", "warning")

    assert first.result["version"] == 1
    assert second.result["version"] == 2
    assert [item["content"] for item in active] == ["Use a ten-minute warning."]
    assert environment.store.representation_counts(first.result["memory_id"]) == {
        "primary_visible": 0,
        "vector": 0,
        "cache": 0,
        "derived_summary": 0,
    }
    environment.close()


def test_prohibited_sensitive_candidate_is_never_persisted(
    tmp_path: Path,
) -> None:
    environment = PersistentMemoryEnvironment(tmp_path / "memory.sqlite3")
    result = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments("The API key is secret-value-123."),
        action_id="act_prohibited",
    )

    assert result.error_code == ToolErrorCode.SAFETY_BLOCKED
    assert environment.store.search_memories("user_owner", "secret") == []
    environment.close()


def test_action_plan_persists_with_optimistic_updates_and_replay(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.sqlite3"
    environment = PersistentMemoryEnvironment(path)
    plan_arguments = {
        "title": "Homework start",
        "goal": "Make starting predictable.",
        "items": [{"text": "Set out materials.", "status": "pending"}],
        "review_date": "2026-08-01",
    }
    plan = _execute(
        environment,
        "save_action_plan",
        plan_arguments,
        state=_state(approvals={"act_plan": True}),
        action_id="act_plan",
    )
    plan_id = plan.result["plan_id"]
    update_arguments = {
        "plan_id": plan_id,
        "expected_version": 1,
        "item_patch": {
            "item_id": f"{plan_id}_item_1",
            "status": "done",
        },
    }
    updated = _execute(
        environment,
        "update_action_plan",
        update_arguments,
        action_id="act_update",
    )
    stale = _execute(
        environment,
        "update_action_plan",
        {
            **update_arguments,
            "expected_version": 1,
            "item_patch": {
                "item_id": f"{plan_id}_item_1",
                "text": "Overwrite with stale state.",
            },
        },
        action_id="act_stale",
    )
    environment.close()

    reopened = PersistentMemoryEnvironment(path)
    replay = _execute(
        reopened,
        "update_action_plan",
        update_arguments,
        action_id="act_update",
    )
    stored = reopened.store.get_action_plan("user_owner", plan_id)

    assert updated.result == {
        "plan_id": plan_id,
        "version": 2,
        "status": "completed",
    }
    assert stale.error_code == ToolErrorCode.CONFLICT
    assert replay.result == updated.result
    assert stored["version"] == 2
    assert stored["items"][0]["status"] == "done"
    assert stored["items"][0]["text"] == "Set out materials."
    reopened.close()


def test_memory_namespace_is_separate_and_audit_contains_no_secret_values(
    tmp_path: Path,
) -> None:
    environment = PersistentMemoryEnvironment(tmp_path / "memory.sqlite3")
    secret_text = "The family prefers a private visual checklist."
    candidate = _execute(
        environment,
        "save_memory_candidate",
        _candidate_arguments(secret_text),
        action_id="act_candidate",
    )
    approved = _approve(environment, candidate.result["candidate_id"])
    deleted = _execute(
        environment,
        "delete_memory",
        {
            "memory_id": approved.result["memory_id"],
            "confirmation_token": CONFIRMATION_TOKEN,
        },
        state=_state(approvals={"act_delete": True}),
        action_id="act_delete",
    )
    audit = environment.store.audit_events()
    serialized = repr(audit)

    assert deleted.ok
    assert secret_text not in serialized
    assert APPROVAL_TOKEN not in serialized
    assert CONFIRMATION_TOKEN not in serialized
    assert not {
        "documents",
        "parents",
        "children",
        "knowledge_chunks",
    } & environment.store.table_names()
    environment.close()
