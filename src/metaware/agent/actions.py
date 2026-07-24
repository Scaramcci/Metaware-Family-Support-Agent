from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class ActionType(StrEnum):
    ASK_USER = "ask_user"
    CALL_TOOL = "call_tool"
    REQUEST_APPROVAL = "request_approval"
    RESPOND = "respond"
    STOP = "stop"


class ActionParseError(ValueError):
    """Raised when model output cannot be converted to a valid public action."""


@dataclass(frozen=True)
class Action:
    type: ActionType
    reason_code: str
    action_id: str = field(default_factory=lambda: f"act_{uuid4().hex}")
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    message: str | None = None
    expected_observation: str | None = None

    @classmethod
    def parse(cls, value: "Action | str | dict[str, Any]") -> "Action":
        if isinstance(value, Action):
            return value
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ActionParseError("model output is not valid JSON") from exc
        if not isinstance(value, dict):
            raise ActionParseError("model output must be a JSON object")

        try:
            action_type = ActionType(value["type"])
        except KeyError as exc:
            raise ActionParseError("action.type is required") from exc
        except ValueError as exc:
            raise ActionParseError("action.type is unsupported") from exc

        reason_code = value.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code.strip():
            raise ActionParseError("reason_code is required")

        tool_name = value.get("tool_name")
        arguments = value.get("arguments", {})
        message = value.get("message")
        expected_observation = value.get("expected_observation")

        if action_type == ActionType.CALL_TOOL:
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ActionParseError("tool_name is required for call_tool")
            if not isinstance(arguments, dict):
                raise ActionParseError("arguments must be an object")

        if action_type in {
            ActionType.ASK_USER,
            ActionType.REQUEST_APPROVAL,
            ActionType.RESPOND,
        }:
            if not isinstance(message, str) or not message.strip():
                raise ActionParseError("message is required")

        action_id = value.get("action_id")
        if action_id is not None and (
            not isinstance(action_id, str) or not action_id.strip()
        ):
            raise ActionParseError("action_id must be a non-empty string")

        return cls(
            type=action_type,
            reason_code=reason_code.strip(),
            action_id=action_id.strip() if action_id else f"act_{uuid4().hex}",
            tool_name=tool_name,
            arguments=arguments,
            message=message,
            expected_observation=expected_observation,
        )

    def fingerprint(self) -> str:
        payload = {
            "type": self.type.value,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "message": self.message,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

