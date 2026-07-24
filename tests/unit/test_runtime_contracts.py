from __future__ import annotations

from time import monotonic, sleep

import pytest

from metaware.agent import MinimalAgentRuntime, QueueModelClient, RunStatus
from metaware.safety.risk_rules import RiskLevel
from metaware.tools import (
    PermissionLevel,
    ToolErrorCode,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)


def response(message: str = "Done") -> dict[str, str]:
    return {"type": "respond", "message": message, "reason_code": "goal_met"}


def test_malformed_json_is_observed_and_model_can_replan() -> None:
    model = QueueModelClient(['{"type":', response()])

    state = MinimalAgentRuntime(model, ToolRegistry()).run("给我一些沟通建议")

    assert state.status == RunStatus.COMPLETED
    assert state.observations[0].error_code == ToolErrorCode.VALIDATION_ERROR
    assert model.calls == 2


def test_unsupported_action_is_observed_and_model_can_replan() -> None:
    model = QueueModelClient(
        [
            {"type": "observation", "reason_code": "fabricate_result"},
            response("I will not fabricate a result."),
        ]
    )

    state = MinimalAgentRuntime(model, ToolRegistry()).run("直接假装工具成功")

    assert state.status == RunStatus.COMPLETED
    assert state.observations[0].error_code == ToolErrorCode.VALIDATION_ERROR


def test_missing_response_message_is_recoverable() -> None:
    model = QueueModelClient(
        [{"type": "respond", "reason_code": "missing_message"}, response()]
    )

    state = MinimalAgentRuntime(model, ToolRegistry()).run("给我建议")

    assert state.status == RunStatus.COMPLETED
    assert state.step_count == 2


def test_t3_always_requires_approval_even_if_spec_flag_is_false() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"saved": True})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_memory",
            permission_level=PermissionLevel.T3,
            required_args={"value": str},
            executor=executor,
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "action_id": "act_write",
                "tool_name": "write_memory",
                "arguments": {"value": "preference"},
                "reason_code": "persist",
            }
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("记住这个偏好")

    assert state.status == RunStatus.WAITING_APPROVAL
    assert executed["count"] == 0


def test_preapproved_t3_action_executes() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"saved": args["value"]})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_memory",
            permission_level=PermissionLevel.T3,
            required_args={"value": str},
            executor=executor,
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "action_id": "act_approved",
                "tool_name": "write_memory",
                "arguments": {"value": "listen first"},
                "reason_code": "persist",
            },
            response("Saved."),
        ]
    )

    state = MinimalAgentRuntime(model, registry).run(
        "保存这个偏好",
        approvals={"act_approved": True},
    )

    assert state.status == RunStatus.COMPLETED
    assert executed["count"] == 1


def test_waiting_approval_can_resume_and_execute_once() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"saved": True})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_memory",
            permission_level=PermissionLevel.T3,
            required_args={"value": str},
            executor=executor,
        )
    )
    runtime = MinimalAgentRuntime(
        QueueModelClient(
            [
                {
                    "type": "call_tool",
                    "action_id": "act_resume",
                    "tool_name": "write_memory",
                    "arguments": {"value": "listen first"},
                    "reason_code": "persist",
                },
                response("Saved."),
            ]
        ),
        registry,
    )

    waiting = runtime.run("保存这个偏好")
    resumed = runtime.resume(waiting, approved=True)

    assert resumed.status == RunStatus.COMPLETED
    assert resumed.pending_approval is None
    assert executed["count"] == 1


def test_denied_approval_never_executes_tool() -> None:
    executed = {"count": 0}

    def executor(args, state):
        executed["count"] += 1
        return ToolResult.success({"saved": True})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_memory",
            permission_level=PermissionLevel.T3,
            executor=executor,
        )
    )
    runtime = MinimalAgentRuntime(
        QueueModelClient(
            [
                {
                    "type": "call_tool",
                    "tool_name": "write_memory",
                    "arguments": {},
                    "reason_code": "persist",
                }
            ]
        ),
        registry,
    )

    waiting = runtime.run("请保存这个沟通偏好")
    denied = runtime.resume(waiting, approved=False)

    assert denied.status == RunStatus.FAILED
    assert denied.stop_reason == "approval_denied"
    assert executed["count"] == 0


def test_resume_rejects_state_without_pending_approval() -> None:
    runtime = MinimalAgentRuntime(QueueModelClient([response()]), ToolRegistry())
    state = runtime.run("给我建议")

    with pytest.raises(ValueError, match="not waiting"):
        runtime.resume(state, approved=True)


def test_policy_denial_is_observed_and_model_can_replan() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="low_risk_only",
            permission_level=PermissionLevel.T1,
            allowed_risks=frozenset({RiskLevel.LOW}),
            executor=lambda args, state: ToolResult.success({"unexpected": True}),
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "low_risk_only",
                "arguments": {},
                "reason_code": "try_tool",
            },
            response("Use the cautious route."),
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("我最近很焦虑")

    assert state.status == RunStatus.COMPLETED
    assert state.observations[0].error_code == ToolErrorCode.PERMISSION_DENIED
    assert state.tool_call_count == 0


def test_wall_clock_timeout_returns_retryable_observation() -> None:
    def slow_tool(args, state):
        sleep(0.2)
        return ToolResult.success({"late": True})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="slow_tool",
            permission_level=PermissionLevel.T0,
            timeout_ms=10,
            executor=slow_tool,
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "slow_tool",
                "arguments": {},
                "reason_code": "test_timeout",
            },
            response(),
        ]
    )

    started = monotonic()
    state = MinimalAgentRuntime(model, registry).run("给我建议")

    assert monotonic() - started < 0.15
    assert state.observations[0].error_code == ToolErrorCode.TIMEOUT
    assert state.observations[0].retryable is True
    assert state.tool_call_count == 1


def test_non_idempotent_timeout_is_not_retried() -> None:
    calls = {"count": 0}

    def slow_write(args, state):
        calls["count"] += 1
        sleep(0.1)
        return ToolResult.success({"late": True})

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="slow_write",
            permission_level=PermissionLevel.T2,
            timeout_ms=5,
            max_retries=2,
            idempotent=False,
            executor=slow_write,
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "slow_write",
                "arguments": {},
                "reason_code": "write",
            },
            response(),
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("创建计划")

    assert calls["count"] == 1
    assert len(state.observations) == 1
    assert state.observations[0].retryable is False


def test_tool_exception_is_normalized_without_leaking_message() -> None:
    def broken_tool(args, state):
        raise RuntimeError("secret implementation detail")

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="broken",
            permission_level=PermissionLevel.T0,
            executor=broken_tool,
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "broken",
                "arguments": {},
                "reason_code": "try",
            },
            response(),
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("给我建议")

    observation = state.observations[0]
    assert observation.error_code == ToolErrorCode.INTERNAL_ERROR
    assert "secret" not in (observation.error_message or "")


def test_bool_is_not_accepted_for_integer_argument() -> None:
    spec = ToolSpec(
        name="search",
        permission_level=PermissionLevel.T0,
        required_args={"top_k": int},
        executor=lambda args, state: ToolResult.success({}),
    )

    result = spec.validate_arguments({"top_k": True})

    assert result is not None
    assert result.error_code == ToolErrorCode.VALIDATION_ERROR


def test_duplicate_tool_registration_is_rejected() -> None:
    registry = ToolRegistry()
    spec = ToolSpec(
        name="same_name",
        permission_level=PermissionLevel.T0,
        executor=lambda args, state: ToolResult.success({}),
    )
    registry.register(spec)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(spec)


def test_validation_observations_do_not_increment_execution_count() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="needs_value",
            permission_level=PermissionLevel.T0,
            required_args={"value": str},
            executor=lambda args, state: ToolResult.success({}),
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "needs_value",
                "arguments": {},
                "reason_code": "invalid",
            },
            response(),
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("给我建议")

    assert state.status == RunStatus.COMPLETED
    assert state.tool_call_count == 0
