from __future__ import annotations

import pytest

from metaware.agent import Action, ActionParseError, AgentState
from metaware.observability.events import build_trace_event


def test_model_cannot_emit_observation_action() -> None:
    with pytest.raises(ActionParseError, match="unsupported"):
        Action.parse({"type": "observation", "reason_code": "fabricated"})


def test_trace_contract_rejects_arbitrary_raw_fields() -> None:
    with pytest.raises(ValueError, match="unsupported fields"):
        build_trace_event(
            {"event": "bad", "node": "test", "raw_text": "private"},
            run_id="run_test",
            risk_level="low",
        )


def test_trace_contract_injects_schema_and_run_metadata() -> None:
    event = build_trace_event(
        {"event": "started", "node": "test"},
        run_id="run_test",
        risk_level="medium",
    )

    assert event == {
        "event": "started",
        "node": "test",
        "schema_version": "1.0",
        "run_id": "run_test",
        "risk_level": "medium",
    }


def test_agent_state_rejects_trace_without_required_identity() -> None:
    state = AgentState(
        thread_id="thread_test",
        user_id_hash="user_test",
        user_message="test",
    )

    with pytest.raises(ValueError, match="requires event and node"):
        state.add_trace({"status": "bad"})
