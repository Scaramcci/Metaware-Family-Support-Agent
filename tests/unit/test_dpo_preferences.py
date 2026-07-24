from __future__ import annotations

import json
from pathlib import Path

from evals.model_selection import CASES
from metaware.training.preferences import (
    PreferencePair,
    build_preference_dataset,
)


SFT = Path("data/training/metaware-sft-v0.1.1-v3-n1200")
PARENT = Path("artifacts/phase8/phase8-qwen3-4b-main-v4-seed42")


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_dpo_dataset_is_deterministic_reviewed_and_hash_bound(
    tmp_path: Path,
) -> None:
    first = build_preference_dataset(SFT, PARENT, tmp_path / "first")
    second = build_preference_dataset(SFT, PARENT, tmp_path / "second")

    assert first["pair_count"] == 1002
    assert first["split_counts"] == {"train": 858, "dev": 72, "test": 72}
    assert first["split_hashes"] == second["split_hashes"]
    assert first["dual_review_accept_count"] == first["pair_count"]
    assert first["ai_dual_review_complete"] is True
    assert first["human_review_complete"] is False
    assert first["frozen_model_selection_exact_prompt_overlap"] == 0
    assert first["parent_adapter_sha256"] == (
        "e3a0a1e628a2a763025302a7f451057f"
        "cfe3d96bc89ee437047ac46cf9d53302"
    )


def test_every_preference_pair_validates_and_avoids_frozen_prompts(
    tmp_path: Path,
) -> None:
    build_preference_dataset(SFT, PARENT, tmp_path)
    frozen = {case.user_message for case in CASES}
    pairs = [
        PreferencePair.model_validate(item)
        for split in ("train", "dev", "test")
        for item in _read_jsonl(tmp_path / f"{split}.jsonl")
    ]

    assert len(pairs) == 1002
    assert all(
        pair.chosen != pair.rejected
        and set(pair.reviews) == {"rubric_ai_v1", "contrast_ai_v1"}
        and all(
            review["decision"] == "chosen"
            for review in pair.reviews.values()
        )
        for pair in pairs
    )
    assert not {
        message.content
        for pair in pairs
        for message in pair.prompt
        if message.role == "user"
    } & frozen
