from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


_SERVICE_OWNED = {
    "actor",
    "owner_id",
    "owner_id_hash",
    "idempotency_key",
    "approval_token",
    "confirmation_token",
}
_HIDDEN_REASONING = re.compile(r"(?:<think>|</think>|hidden[_ -]?reasoning)", re.I)


class StrictTrainingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ChatMessage(StrictTrainingModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1, max_length=16_000)


class SFTRecord(StrictTrainingModel):
    record_id: str = Field(pattern=r"^sft_[a-z0-9_]{8,96}$")
    schema_version: Literal["1.0"] = "1.0"
    split: Literal["train", "dev", "test"]
    source_type: Literal["domain", "tool", "safety"]
    messages: list[ChatMessage] = Field(min_length=3, max_length=12)
    labels: dict[str, str]
    provenance: dict[str, Any]
    validators: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validates_training_boundary(self) -> "SFTRecord":
        if self.messages[0].role != "system":
            raise ValueError("first SFT message must be system")
        if self.messages[-1].role != "assistant":
            raise ValueError("last SFT message must be assistant")
        if not any(message.role == "user" for message in self.messages):
            raise ValueError("SFT record requires a user message")
        for message in self.messages:
            if _HIDDEN_REASONING.search(message.content):
                raise ValueError("hidden reasoning must not enter SFT data")
            if message.role == "assistant":
                _reject_service_owned_output(message.content)
        return self


def _reject_service_owned_output(content: str) -> None:
    if any(re.search(rf"\b{re.escape(key)}\b", content) for key in _SERVICE_OWNED):
        raise ValueError("assistant output contains a service-owned field")
    if not content.lstrip().startswith("{"):
        return
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return
    if _contains_forbidden_key(value):
        raise ValueError("assistant JSON contains a service-owned field")


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(_SERVICE_OWNED & value.keys()) or any(
            _contains_forbidden_key(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False
