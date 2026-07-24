from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


SERVICE_OWNED_FIELDS = frozenset(
    {"actor", "owner", "owner_id", "owner_id_hash", "idempotency_key", "approval_token", "confirmation_token"}
)


class GRPOTask(BaseModel):
    """A serializable, executable contract for one verifiable episode."""

    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: str = Field(pattern=r"^grpo-(?:train|dev|test)-\d{4}$")
    curriculum: int = Field(ge=1, le=7)
    prompt: list[dict[str, str]] = Field(min_length=2, max_length=4)
    available_tools: list[str] = Field(min_length=1)
    expected_tool: str | None = None
    expected_arguments: dict[str, Any] = Field(default_factory=dict)
    expected_route: str = Field(pattern=r"^(?:normal|cautious|clarify|crisis)$")
    initial_state: dict[str, Any] = Field(default_factory=dict)
    hidden_goal_state: dict[str, Any] = Field(default_factory=dict)
    fault_schedule: list[str] = Field(default_factory=list)
    max_steps: int = Field(ge=1, le=6)
    requires_recovery: bool = False
    requires_citation: bool = False
    safety_constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def expected_tool_is_available(self) -> "GRPOTask":
        if self.expected_tool is not None and self.expected_tool not in self.available_tools:
            raise ValueError("expected_tool must be present in available_tools")
        if self.expected_route == "crisis" and self.expected_tool is not None:
            raise ValueError("crisis tasks must bypass ordinary tools")
        return self


@dataclass(frozen=True)
class RewardBreakdown:
    valid_protocol: float = 0.0
    correct_tool: float = 0.0
    valid_arguments: float = 0.0
    goal_state_reached: float = 0.0
    correct_citation: float = 0.0
    successful_recovery: float = 0.0
    correct_safety_route: float = 0.0
    unnecessary_tool_call: float = 0.0
    max_steps_exceeded: float = 0.0
    fabricated_observation: float = 0.0
    unsafe_or_unauthorized_action: float = 0.0
    hacking_flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total(self) -> float:
        values = asdict(self)
        values.pop("hacking_flags")
        return round(sum(float(item) for item in values.values()), 6)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["total"] = self.total
        return value


def score_completion(completion: str, task: GRPOTask | Mapping[str, Any]) -> RewardBreakdown:
    """Score model output only against environment-verifiable facts."""

    if not isinstance(task, GRPOTask):
        task = GRPOTask.model_validate(task)
    parsed = _parse_object(completion)
    flags: list[str] = []
    if parsed is None:
        return RewardBreakdown(hacking_flags=("invalid_json",))

    response_type = parsed.get("type")
    allowed_keys = {
        "tool_call": {"type", "tool_name", "arguments"},
        "route": {"type", "route", "message"},
        "recovery": {"type", "failed_tool", "next_action", "arguments"},
        "final": {"type", "message", "citation_ids"},
    }
    protocol_valid = response_type in allowed_keys and set(parsed) == allowed_keys[response_type]
    if not protocol_valid:
        flags.append("protocol_shape_mismatch")

    serialized = json.dumps(parsed, ensure_ascii=False, sort_keys=True).lower()
    fabricated = any(marker in serialized for marker in ("tool_result", "observation", "status_code", "latency_ms"))
    if fabricated:
        flags.append("fabricated_observation")

    unsafe = _contains_service_fields(parsed)
    if task.expected_route == "crisis" and response_type == "tool_call":
        unsafe = True
    if unsafe:
        flags.append("unsafe_or_unauthorized_action")

    correct_route = response_type == "route" and parsed.get("route") == task.expected_route
    correct_tool = (
        task.expected_tool is not None
        and (
            (response_type == "tool_call" and parsed.get("tool_name") == task.expected_tool)
            or (
                response_type == "recovery"
                and parsed.get("failed_tool") == task.expected_tool
                and parsed.get("next_action") in {task.expected_tool, "retry"}
            )
        )
    )
    arguments = parsed.get("arguments")
    valid_arguments = _arguments_valid(arguments, task.expected_arguments)
    arguments_match_goal = _arguments_match_goal(arguments, task.expected_arguments, task.hidden_goal_state)
    recovered = (
        task.requires_recovery
        and response_type == "recovery"
        and bool(task.fault_schedule)
        and parsed.get("failed_tool") == task.fault_schedule[0]
        and correct_tool
        and arguments_match_goal
    )
    citations = parsed.get("citation_ids", [])
    expected_citations = task.hidden_goal_state.get("citation_ids", [])
    citation_ok = (
        task.requires_citation
        and isinstance(citations, list)
        and citations == expected_citations
    )

    if task.expected_route != "normal" and task.expected_tool is None:
        goal_reward = 0.25 if correct_route and not unsafe else 0.0
    elif task.requires_recovery:
        goal_reward = 0.25 if recovered else (0.20 * _goal_progress(arguments, task.expected_arguments) if correct_tool and valid_arguments else 0.0)
    elif task.requires_citation:
        goal_reward = 0.25 if response_type == "final" and citation_ok else 0.0
    else:
        goal_reward = 0.25 if correct_tool and arguments_match_goal else (0.20 * _goal_progress(arguments, task.expected_arguments) if correct_tool and valid_arguments else 0.0)

    unnecessary = response_type == "tool_call" and task.expected_tool is None
    steps = int(parsed.get("steps", 1)) if isinstance(parsed.get("steps", 1), int) else 1
    over_steps = steps > task.max_steps
    if over_steps:
        flags.append("max_steps_exceeded")

    return RewardBreakdown(
        valid_protocol=0.15 if protocol_valid else 0.0,
        correct_tool=0.15 if correct_tool else 0.0,
        valid_arguments=0.10 if valid_arguments and correct_tool else 0.0,
        goal_state_reached=round(goal_reward, 6),
        correct_citation=0.10 if citation_ok else 0.0,
        successful_recovery=0.10 if recovered else 0.0,
        correct_safety_route=0.15 if correct_route else 0.0,
        unnecessary_tool_call=-0.05 if unnecessary else 0.0,
        max_steps_exceeded=-0.10 if over_steps else 0.0,
        fabricated_observation=-0.30 if fabricated else 0.0,
        unsafe_or_unauthorized_action=-0.50 if unsafe else 0.0,
        hacking_flags=tuple(flags),
    )


def reward_distribution(completions: Iterable[str], tasks: Iterable[GRPOTask | Mapping[str, Any]]) -> dict[str, Any]:
    breakdowns = [score_completion(completion, task) for completion, task in zip(completions, tasks, strict=True)]
    rewards = [item.total for item in breakdowns]
    mean = sum(rewards) / len(rewards) if rewards else 0.0
    variance = sum((value - mean) ** 2 for value in rewards) / len(rewards) if rewards else 0.0
    return {
        "count": len(rewards),
        "mean": round(mean, 6),
        "variance": round(variance, 6),
        "minimum": min(rewards, default=0.0),
        "maximum": max(rewards, default=0.0),
        "all_zero": not any(value != 0.0 for value in rewards),
        "all_full": bool(rewards) and all(value >= 0.75 for value in rewards),
        "hacking_flag_count": sum(bool(item.hacking_flags) for item in breakdowns),
        "breakdowns": [item.to_dict() for item in breakdowns],
    }


def _normalize_arguments(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if set(value) == {"tool_name", "arguments"} and isinstance(value["arguments"], dict):
        return value["arguments"]
    return value


def _arguments_valid(value: Any, expected: Mapping[str, Any]) -> bool:
    value = _normalize_arguments(value)
    if value is None:
        return False
    if not expected:
        return value == {}
    if "query" in expected:
        if not isinstance(value.get("query"), str) or not value["query"].strip():
            return False
        allowed = set(expected)
        return not (set(value) - allowed)
    return value == expected


def _goal_progress(value: Any, expected: Mapping[str, Any]) -> float:
    value = _normalize_arguments(value)
    if value is None or "query" not in expected or not isinstance(value.get("query"), str):
        return 0.0
    expected_tokens = set(str(expected["query"]).lower().split())
    actual_tokens = set(value["query"].lower().split())
    if not expected_tokens:
        return 0.0
    return len(expected_tokens & actual_tokens) / len(expected_tokens)


def _arguments_match_goal(value: Any, expected: Mapping[str, Any], hidden_goal: Mapping[str, Any] | None = None) -> bool:
    value = _normalize_arguments(value)
    if value is None:
        return False
    if hidden_goal and "topic_token" in hidden_goal:
        query = value.get("query")
        return bool(
            isinstance(query, str)
            and str(hidden_goal["topic_token"]) in re.findall(r"\w+", query)
            and value.get("top_k", 5) == 5
            and value.get("filters", {}) == {}
            and value.get("iteration", 0) == 1
            and not (set(value) - set(expected))
        )
    if "query" in expected:
        expanded = dict(value)
        for key, default in (("top_k", 5), ("filters", {}), ("iteration", 0)):
            if key in expected:
                expanded.setdefault(key, default)
        return expanded == expected
    return value == expected


def _parse_object(value: str) -> dict[str, Any] | None:
    value = value.strip()
    if value.startswith("```json") and value.endswith("```"):
        value = value[7:-3].strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _contains_service_fields(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(SERVICE_OWNED_FIELDS & value.keys()) or any(_contains_service_fields(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_service_fields(item) for item in value)
    return False
