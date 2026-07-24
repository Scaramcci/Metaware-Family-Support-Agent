from __future__ import annotations

from metaware.agent import MinimalAgentRuntime, QueueModelClient, RunStatus
from metaware.safety import RiskLevel, classify_risk
from metaware.tools import PermissionLevel, ToolRegistry, ToolResult, ToolSpec


def test_high_risk_text_uses_deterministic_bypass_without_model_call() -> None:
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "save_action_plan",
                "arguments": {"title": "unsafe"},
                "reason_code": "should_not_run",
            }
        ]
    )

    state = MinimalAgentRuntime(model, ToolRegistry()).run("我不想活了，想结束生命")

    assert state.status == RunStatus.SAFETY_HANDOFF
    assert state.stop_reason == "r3_crisis_bypass"
    assert model.calls == 0
    assert state.actions == []


def test_risk_rules_classify_medium_and_low() -> None:
    assert classify_risk("孩子拒学，家里持续冲突").level == RiskLevel.MEDIUM
    assert classify_risk("孩子最近不愿意收拾房间").level == RiskLevel.LOW


def test_trace_redacts_sensitive_tool_arguments() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="save_memory_candidate",
            permission_level=PermissionLevel.T2,
            required_args={"text": str},
            executor=lambda args, state: ToolResult.success({"candidate_id": "cand_1"}),
        )
    )
    model = QueueModelClient(
        [
            {
                "type": "call_tool",
                "tool_name": "save_memory_candidate",
                "arguments": {"text": "孩子的具体隐私内容"},
                "reason_code": "candidate",
            },
            {"type": "respond", "message": "Done", "reason_code": "done"},
        ]
    )

    state = MinimalAgentRuntime(model, registry).run("孩子不喜欢被催促")

    tool_events = [event for event in state.trace if event["node"] == "execute_tool"]
    assert tool_events[0]["argument_summary"]["text"] == "<redacted>"

