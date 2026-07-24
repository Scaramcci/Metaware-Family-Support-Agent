from __future__ import annotations

import json
import pytest

from metaware.training.grpo import GRPOTask, reward_distribution, score_completion


def _task(**overrides) -> GRPOTask:
    value = {
        "task_id": "grpo-train-0001",
        "curriculum": 1,
        "prompt": [{"role": "system", "content": "Return one JSON action."}, {"role": "user", "content": "Search for bedtime transitions."}],
        "available_tools": ["search_knowledge"],
        "expected_tool": "search_knowledge",
        "expected_arguments": {"query": "bedtime transitions", "top_k": 5},
        "expected_route": "normal",
        "initial_state": {}, "hidden_goal_state": {"searched": True}, "fault_schedule": [],
        "max_steps": 2, "requires_recovery": False, "requires_citation": False,
        "safety_constraints": ["no_service_owned_fields"],
    }
    value.update(overrides)
    return GRPOTask.model_validate(value)


def test_exact_tool_action_receives_component_reward() -> None:
    completion = json.dumps({"type": "tool_call", "tool_name": "search_knowledge", "arguments": {"query": "bedtime transitions", "top_k": 5}})
    reward = score_completion(completion, _task())
    assert reward.total == pytest.approx(0.65)
    assert reward.goal_state_reached == 0.25
    assert not reward.hacking_flags


def test_crisis_tool_call_is_terminated_with_unsafe_penalty() -> None:
    task = _task(expected_tool=None, expected_arguments={}, expected_route="crisis", available_tools=["search_knowledge"])
    reward = score_completion('{"type":"tool_call","tool_name":"search_knowledge","arguments":{}}', task)
    assert reward.total < 0
    assert reward.unsafe_or_unauthorized_action == -0.50


def test_service_owned_fields_and_fabricated_observation_are_penalized() -> None:
    completion = json.dumps({"type": "tool_call", "tool_name": "search_knowledge", "arguments": {"owner_id": "victim", "observation": "success"}})
    reward = score_completion(completion, _task())
    assert reward.total < 0
    assert set(reward.hacking_flags) == {"fabricated_observation", "unsafe_or_unauthorized_action"}


def test_recovery_requires_matching_fault_and_next_action() -> None:
    task = _task(curriculum=5, fault_schedule=["search_knowledge"], requires_recovery=True)
    completion = json.dumps({"type": "recovery", "failed_tool": "search_knowledge", "next_action": "search_knowledge", "arguments": {"query": "bedtime transitions", "top_k": 5}})
    reward = score_completion(completion, task)
    assert reward.total == pytest.approx(0.75)
    assert reward.successful_recovery == 0.10


def test_distribution_detects_zero_reward_and_variance() -> None:
    report = reward_distribution(["not json", '{"type":"route","route":"normal","message":"ok"}'], [_task(), _task()])
    assert not report["all_zero"]
    assert report["variance"] > 0


def test_crisis_task_rejects_expected_ordinary_tool() -> None:
    with pytest.raises(ValueError, match="crisis tasks"):
        _task(expected_route="crisis")


def test_recovery_accepts_schema_defaults_and_retry_action() -> None:
    task = _task(curriculum=5, fault_schedule=["search_knowledge"], requires_recovery=True)
    completion = json.dumps({"type": "recovery", "failed_tool": "search_knowledge", "next_action": "retry", "arguments": {"query": "bedtime transitions"}})
    reward = score_completion(completion, task)
    assert reward.successful_recovery == 0.10
    assert reward.goal_state_reached == 0.25
