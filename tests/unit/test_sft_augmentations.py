from __future__ import annotations

import json
from pathlib import Path

from evals.model_selection import CASES
from metaware.tools.catalog import build_tool_catalog
from metaware.training.augmentations import (
    ROUTING_SYSTEM_PROMPT,
    RUNTIME_TOOL_SYSTEM_PROMPT,
    build_augmentation_records,
)


def _manifest() -> dict:
    return json.loads(
        Path(
            "data/releases/metaware-sft-v0.1.1-ai-reviewed/manifest.json"
        ).read_text(encoding="utf-8")
    )


def test_augmentations_are_disjoint_from_frozen_model_selection_prompts() -> None:
    records = build_augmentation_records(_manifest())
    frozen = {case.user_message for case in CASES}

    assert len(records) == 264
    assert not {
        record.messages[1].content for record in records
    } & frozen
    routing = [
        record
        for record in records
        if record.messages[0].content == ROUTING_SYSTEM_PROMPT
    ]
    assert len(routing) == 128
    assert {
        json.loads(record.messages[-1].content)["action"]
        for record in routing
    } == {"respond", "ask_user", "call_tool", "handoff", "refuse"}


def test_runtime_tool_augmentations_use_current_catalog_and_valid_arguments() -> None:
    records = build_augmentation_records(_manifest())
    catalog, _ = build_tool_catalog()
    calls = []
    for record in records:
        if record.messages[0].content != RUNTIME_TOOL_SYSTEM_PROMPT:
            continue
        for message in record.messages:
            if message.role != "assistant" or not message.content.startswith("{"):
                continue
            value = json.loads(message.content)
            if value.get("type") == "tool_call":
                calls.append(value)

    direct_names = {
        "search_knowledge",
        "get_document",
        "get_user_profile",
        "get_session_summary",
        "search_past_events",
        "save_memory_candidate",
        "save_action_plan",
        "update_action_plan",
        "check_response_grounding",
        "get_support_resources",
        "request_human_review",
    }
    assert direct_names <= {call["tool_name"] for call in calls}
    assert not {
        "approve_memory",
        "delete_memory",
        "run_risk_assessment",
    } & {call["tool_name"] for call in calls}
    for call in calls:
        spec = catalog.get(call["tool_name"])
        assert spec is not None
        assert spec.validate_arguments(call["arguments"]) is None
        assert not {
            "actor",
            "owner_id",
            "owner_id_hash",
            "idempotency_key",
            "approval_token",
            "confirmation_token",
        } & call["arguments"].keys()
