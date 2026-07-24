from __future__ import annotations

from dataclasses import dataclass

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from metaware.agent import RunStatus
from metaware.agent.graph import LangGraphRuntime
from metaware.tools import PermissionLevel, ToolRegistry, ToolResult, ToolSpec


@dataclass
class StateAwareModel:
    def propose_action(self, state, tools):
        if state.observations:
            return {
                "type": "respond",
                "message": "Recovered.",
                "reason_code": "goal_met",
            }
        return {
            "type": "call_tool",
            "action_id": "act_crash",
            "tool_name": "write_plan",
            "arguments": {"title": "plan"},
            "reason_code": "write",
        }


class CrashBeforeExecutionRuntime(LangGraphRuntime):
    def __post_init__(self) -> None:
        self._crash_once = True
        super().__post_init__()

    def _execute_tool(self, state):
        if self._crash_once:
            self._crash_once = False
            raise RuntimeError("injected crash before tool")
        return super()._execute_tool(state)


class CrashAfterExecutionRuntime(LangGraphRuntime):
    def __post_init__(self) -> None:
        self._crash_once = True
        super().__post_init__()

    def _execute_tool(self, state):
        update = super()._execute_tool(state)
        if self._crash_once:
            self._crash_once = False
            raise RuntimeError("injected crash after tool")
        return update


def registry_with_idempotent_write(physical_writes: dict[str, ToolResult]) -> ToolRegistry:
    def executor(args, state):
        key = args["idempotency_key"]
        physical_writes.setdefault(
            key,
            ToolResult.success({"plan_id": "plan_1"}),
        )
        return physical_writes[key]

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_plan",
            permission_level=PermissionLevel.T2,
            required_args={"title": str},
            executor=executor,
        )
    )
    return registry


def test_crash_before_tool_resumes_without_duplicate_write() -> None:
    writes: dict[str, ToolResult] = {}
    saver = InMemorySaver()
    registry = registry_with_idempotent_write(writes)
    crashing = CrashBeforeExecutionRuntime(StateAwareModel(), registry, saver)

    with pytest.raises(RuntimeError, match="before tool"):
        crashing.start("请创建一个沟通计划", thread_id="thread_crash_before")

    recovered = LangGraphRuntime(StateAwareModel(), registry, saver).continue_thread(
        "thread_crash_before"
    )

    assert recovered.state.status == RunStatus.COMPLETED
    assert list(writes) == ["thread_crash_before:act_crash"]


def test_crash_after_tool_replay_uses_same_idempotency_key() -> None:
    writes: dict[str, ToolResult] = {}
    physical_write_count = {"count": 0}

    def executor(args, state):
        key = args["idempotency_key"]
        if key not in writes:
            physical_write_count["count"] += 1
            writes[key] = ToolResult.success({"plan_id": "plan_1"})
        return writes[key]

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_plan",
            permission_level=PermissionLevel.T2,
            required_args={"title": str},
            executor=executor,
        )
    )
    saver = InMemorySaver()
    crashing = CrashAfterExecutionRuntime(StateAwareModel(), registry, saver)

    with pytest.raises(RuntimeError, match="after tool"):
        crashing.start("请创建一个沟通计划", thread_id="thread_crash_after")

    recovered = LangGraphRuntime(StateAwareModel(), registry, saver).continue_thread(
        "thread_crash_after"
    )

    assert recovered.state.status == RunStatus.COMPLETED
    assert physical_write_count["count"] == 1
    assert list(writes) == ["thread_crash_after:act_crash"]
