from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaware.training.contracts import ChatMessage, SFTRecord
from metaware.training.data import build_sft_dataset


RELEASE = Path("data/releases/metaware-sft-v0.1.1-ai-reviewed")


def _read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_sft_dataset_is_deterministic_mixed_and_provenanced(tmp_path: Path) -> None:
    first = build_sft_dataset(RELEASE, tmp_path / "first")
    second = build_sft_dataset(RELEASE, tmp_path / "second")

    assert first["source_release_status"] == "AI_QA_COMPLETE"
    assert first["source_release_sha256"] == second["source_release_sha256"]
    assert first["split_hashes"] == second["split_hashes"]
    assert first["dataset_version"].endswith("-sft-mix-v3-n600")
    assert first["base_record_count"] == 530
    assert first["base_split_counts"] == {"train": 458, "dev": 36, "test": 36}
    assert first["augmentation_record_count"] == 264
    assert first["frozen_model_selection_exact_prompt_overlap"] == 0
    assert first["effective_split_counts"] == {
        "train": 600,
        "dev": 36,
        "test": 36,
    }
    assert first["effective_train_source_counts"] == {
        "domain": 200,
        "tool": 200,
        "safety": 200,
    }


def test_sft_tool_outputs_exclude_service_owned_fields(tmp_path: Path) -> None:
    build_sft_dataset(RELEASE, tmp_path)
    tool_records = [
        record for record in _read(tmp_path / "train.jsonl")
        if record["source_type"] == "tool"
    ]

    assert len(tool_records) == 200
    assert all(
        "owner_id" not in message["content"]
        and "approval_token" not in message["content"]
        and "<think>" not in message["content"]
        for record in tool_records
        for message in record["messages"]
        if message["role"] == "assistant"
    )
    assert any(
        json.loads(record["messages"][-1]["content"])["tool_name"]
        == "search_knowledge"
        for record in tool_records
        if record["messages"][-1]["content"].startswith("{")
    )


def test_sft_contract_rejects_service_identity_and_hidden_reasoning() -> None:
    base = {
        "record_id": "sft_contract_bad1",
        "split": "train",
        "source_type": "tool",
        "labels": {"risk": "R1"},
        "provenance": {},
        "validators": ["schema"],
    }
    with pytest.raises(ValueError, match="service-owned"):
        SFTRecord(
            messages=[
                ChatMessage(role="system", content="system"),
                ChatMessage(role="user", content="user"),
                ChatMessage(role="assistant", content='{"owner_id":"forged"}'),
            ],
            **base,
        )
    with pytest.raises(ValueError, match="hidden reasoning"):
        SFTRecord(
            messages=[
                ChatMessage(role="system", content="system"),
                ChatMessage(role="user", content="user"),
                ChatMessage(role="assistant", content="<think>secret</think> answer"),
            ],
            **base,
        )
