from __future__ import annotations

from pathlib import Path

from metaware.agent.state import AgentState
from metaware.memory import PersistentMemoryEnvironment
from metaware.tools.catalog import build_tool_catalog
from metaware.tools.mock_environment import TOOL_SCOPES
from metaware.tools.protocols import ToolErrorCode


ALL_SCOPES = frozenset(scope for values in TOOL_SCOPES.values() for scope in values)


def _state(*, approved: bool = False) -> AgentState:
    return AgentState(
        thread_id="thread_profile",
        user_id_hash="user_profile",
        user_message="Remember my communication preference.",
        scopes=ALL_SCOPES,
        approvals={"approve_profile": True} if approved else {},
    )


def test_semantic_profile_only_exposes_approved_active_memory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "memory.sqlite3"
    environment = PersistentMemoryEnvironment(path)
    catalog, _ = build_tool_catalog(environment)
    candidate_spec = catalog.get("save_memory_candidate")
    approve_spec = catalog.get("approve_memory")
    profile_spec = catalog.get("get_user_profile")
    assert candidate_spec and approve_spec and profile_spec

    candidate = candidate_spec.execute(
        {
            "candidate_text": "brief and concrete",
            "memory_type": "preference",
            "purpose": "personalize communication style",
            "ttl_days": 30,
            "source_ids": ["message_profile"],
            "idempotency_key": "thread_profile:candidate_profile",
        },
        _state(),
    )
    before = profile_spec.execute(
        {"fields": ["communication_preferences"]},
        _state(),
    )
    approved = approve_spec.execute(
        {
            "candidate_id": candidate.result["candidate_id"],
            "approval_token": "trusted-profile-token",
            "idempotency_key": "thread_profile:approve_profile",
        },
        _state(approved=True),
    )
    environment.close()

    reopened = PersistentMemoryEnvironment(path)
    reopened_catalog, _ = build_tool_catalog(reopened)
    profile = reopened_catalog.get("get_user_profile")
    assert profile is not None
    after = profile.execute(
        {"fields": ["communication_preferences"]},
        _state(),
    )

    assert before.error_code == ToolErrorCode.NOT_FOUND
    assert approved.ok
    assert after.result["profile"] == {
        "communication_preferences": "brief and concrete"
    }
    assert after.result["provenance"][
        "communication_preferences"
    ] == approved.result["memory_id"]
    reopened.close()
