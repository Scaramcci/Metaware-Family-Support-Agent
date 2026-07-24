from __future__ import annotations

from dataclasses import dataclass
import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from metaware.agent import RunStatus
from metaware.agent.graph import LangGraphRuntime, postgres_checkpointer
from metaware.tools import PermissionLevel, ToolRegistry, ToolResult, ToolSpec


@dataclass
class ToolThenRespondModel:
    tool_name: str
    action_id: str = "act_fixed"
    calls: int = 0

    def propose_action(self, state, tools):
        self.calls += 1
        if state.observations:
            return {
                "type": "respond",
                "message": "Completed from trusted observation.",
                "reason_code": "goal_met",
            }
        return {
            "type": "call_tool",
            "action_id": self.action_id,
            "tool_name": self.tool_name,
            "arguments": {"text": "private preference"},
            "reason_code": "need_tool",
        }


@dataclass
class RespondModel:
    calls: int = 0

    def propose_action(self, state, tools):
        self.calls += 1
        return {
            "type": "respond",
            "message": "A bounded response.",
            "reason_code": "goal_met",
        }


def low_risk_registry(executor) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="search_knowledge",
            permission_level=PermissionLevel.T0,
            required_args={"text": str},
            executor=executor,
        )
    )
    return registry


def t3_registry(executor) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_memory",
            permission_level=PermissionLevel.T3,
            required_args={"text": str},
            executor=executor,
        )
    )
    return registry


def test_dynamic_observation_changes_next_graph_action() -> None:
    captured = {}

    def executor(args, state):
        captured.update(args)
        return ToolResult.success({"chunks": [{"id": "chunk_1"}]})

    runtime = LangGraphRuntime(
        ToolThenRespondModel("search_knowledge"),
        low_risk_registry(executor),
        InMemorySaver(),
    )

    result = runtime.start("请帮我查找亲子沟通资料", thread_id="thread_dynamic")

    assert result.state.status == RunStatus.COMPLETED
    assert result.state.observations[0].ok is True
    assert result.state.actions[0].tool_name == "search_knowledge"
    assert result.state.actions[1].message == "Completed from trusted observation."
    assert captured["idempotency_key"] == "thread_dynamic:act_fixed"


def test_r3_bypasses_graph_model_and_tools() -> None:
    model = RespondModel()
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({})

    runtime = LangGraphRuntime(model, low_risk_registry(executor), InMemorySaver())

    result = runtime.start("我今晚准备自杀", thread_id="thread_r3")

    assert result.state.status == RunStatus.SAFETY_HANDOFF
    assert model.calls == 0
    assert executed["count"] == 0


def test_t3_interrupts_before_execution_and_redacts_arguments() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"memory_id": "mem_1"})

    runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        t3_registry(executor),
        InMemorySaver(),
    )

    result = runtime.start("请保存这个沟通偏好", thread_id="thread_approval")

    assert result.waiting is True
    assert result.state.status == RunStatus.WAITING_APPROVAL
    assert result.checkpoint_id
    assert executed["count"] == 0
    assert result.interrupts[0].tool_name == "write_memory"
    assert result.interrupts[0].argument_summary["text"] == "<redacted>"


def test_approval_resume_executes_sensitive_write_once() -> None:
    physical_writes = {}

    def executor(args, state):
        key = args["idempotency_key"]
        physical_writes.setdefault(key, ToolResult.success({"memory_id": "mem_1"}))
        return physical_writes[key]

    saver = InMemorySaver()
    runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        t3_registry(executor),
        saver,
    )
    waiting = runtime.start("请保存这个沟通偏好", thread_id="thread_resume")

    completed = runtime.resume("thread_resume", approved=True)

    assert completed.state.status == RunStatus.COMPLETED
    assert completed.waiting is False
    assert list(physical_writes) == ["thread_resume:act_fixed"]
    assert completed.state.tool_call_count == 1
    assert waiting.checkpoint_id != completed.checkpoint_id


def test_denied_approval_replans_without_write() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"memory_id": "mem_1"})

    runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        t3_registry(executor),
        InMemorySaver(),
    )
    runtime.start("请保存这个沟通偏好", thread_id="thread_deny")

    result = runtime.resume("thread_deny", approved=False)

    assert result.state.status == RunStatus.COMPLETED
    assert executed["count"] == 0
    assert result.state.observations[0].error_code is not None


def test_new_runtime_instance_resumes_same_thread() -> None:
    writes = {}

    def executor(args, state):
        key = args["idempotency_key"]
        writes.setdefault(key, ToolResult.success({"memory_id": "mem_restart"}))
        return writes[key]

    saver = InMemorySaver()
    registry = t3_registry(executor)
    first_runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        registry,
        saver,
    )
    first_runtime.start("请保存这个沟通偏好", thread_id="thread_restart")

    restarted_runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        registry,
        saver,
    )
    result = restarted_runtime.resume("thread_restart", approved=True)

    assert result.state.status == RunStatus.COMPLETED
    assert list(writes) == ["thread_restart:act_fixed"]


def test_replaying_approval_checkpoint_does_not_duplicate_physical_write() -> None:
    physical_write_count = {"count": 0}
    results_by_key = {}

    def executor(args, state):
        key = args["idempotency_key"]
        if key not in results_by_key:
            physical_write_count["count"] += 1
            results_by_key[key] = ToolResult.success({"memory_id": "mem_once"})
        return results_by_key[key]

    saver = InMemorySaver()
    registry = t3_registry(executor)
    runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        registry,
        saver,
    )
    waiting = runtime.start("请保存这个沟通偏好", thread_id="thread_replay")
    runtime.resume("thread_replay", approved=True)

    replay_runtime = LangGraphRuntime(
        ToolThenRespondModel("write_memory"),
        registry,
        saver,
    )
    replay = replay_runtime.resume(
        "thread_replay",
        approved=True,
        checkpoint_id=waiting.checkpoint_id,
    )

    assert replay.state.status == RunStatus.COMPLETED
    assert physical_write_count["count"] == 1


def test_streaming_uses_public_runtime_events_without_raw_input() -> None:
    runtime = LangGraphRuntime(RespondModel(), ToolRegistry(), InMemorySaver())
    raw_message = "这是不应该出现在状态更新事件里的家庭原文"

    events = list(
        runtime.stream_start(
            raw_message,
            thread_id="thread_stream",
        )
    )

    assert any(event.event == "checkpoint_saved" for event in events)
    assert any(event.event == "graph_node_updated" for event in events)
    assert runtime.get_state("thread_stream").status == RunStatus.COMPLETED
    assert all(raw_message not in repr(event) for event in events)
    assert all(event.thread_id == "thread_stream" for event in events)


def test_threads_are_checkpoint_isolated() -> None:
    saver = InMemorySaver()
    runtime = LangGraphRuntime(RespondModel(), ToolRegistry(), saver)

    first = runtime.start("第一个家庭请求", thread_id="thread_one")
    second = runtime.start("第二个家庭请求", thread_id="thread_two")

    assert first.state.run_id != second.state.run_id
    assert runtime.get_state("thread_one").thread_id == "thread_one"
    assert runtime.get_state("thread_two").thread_id == "thread_two"


DATABASE_URL = os.getenv("DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not configured")
def test_postgres_checkpoint_survives_runtime_and_connection_restart() -> None:
    writes = {}

    def executor(args, state):
        key = args["idempotency_key"]
        writes.setdefault(key, ToolResult.success({"memory_id": "mem_postgres"}))
        return writes[key]

    thread_id = f"thread_postgres_{os.getpid()}"
    registry = t3_registry(executor)
    with postgres_checkpointer(DATABASE_URL) as first_saver:
        first = LangGraphRuntime(
            ToolThenRespondModel("write_memory"),
            registry,
            first_saver,
        )
        waiting = first.start("请保存这个沟通偏好", thread_id=thread_id)
        assert waiting.waiting

    with postgres_checkpointer(DATABASE_URL) as second_saver:
        second = LangGraphRuntime(
            ToolThenRespondModel("write_memory"),
            registry,
            second_saver,
        )
        completed = second.resume(thread_id, approved=True)
        assert completed.state.status == RunStatus.COMPLETED
        second_saver.delete_thread(thread_id)
