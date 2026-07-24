import pytest

from metaware.agent import Action, ActionParseError


def test_action_id_must_be_a_non_empty_string() -> None:
    with pytest.raises(ActionParseError, match="action_id"):
        Action.parse(
            {
                "type": "respond",
                "reason_code": "done",
                "message": "ok",
                "action_id": [],
            }
        )


def test_request_approval_requires_user_facing_message() -> None:
    with pytest.raises(ActionParseError, match="message"):
        Action.parse({"type": "request_approval", "reason_code": "sensitive_write"})
