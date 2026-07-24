from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RuntimeEvent:
    event: str
    thread_id: str
    node: str
    status: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "1.0"


def summarize_update(node: str, update: dict[str, Any]) -> RuntimeEvent:
    current_action = update.get("current_action")
    observations = update.get("observations")
    data: dict[str, Any] = {}
    if isinstance(current_action, dict):
        data["action_id"] = current_action.get("action_id")
        data["action_type"] = current_action.get("type")
        data["tool_name"] = current_action.get("tool_name")
        data["reason_code"] = current_action.get("reason_code")
    if isinstance(observations, list) and observations:
        latest = observations[-1]
        data["observation_ok"] = latest.get("ok")
        data["error_code"] = latest.get("error_code")
    for key in ("step_count", "tool_call_count", "stop_reason"):
        if key in update:
            data[key] = update[key]
    if "answer" in update:
        data["answer"] = update["answer"]
    return RuntimeEvent(
        event="graph_node_updated",
        thread_id=str(update.get("thread_id", "")),
        node=node,
        status=update.get("status"),
        data={key: value for key, value in data.items() if value is not None},
    )


def checkpoint_event(thread_id: str, data: dict[str, Any]) -> RuntimeEvent:
    config = data.get("config", {})
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    return RuntimeEvent(
        event="checkpoint_saved",
        thread_id=thread_id,
        node=str(data.get("metadata", {}).get("source", "runtime")),
        data={
            "checkpoint_id": configurable.get("checkpoint_id"),
            "step": data.get("metadata", {}).get("step"),
        },
    )
