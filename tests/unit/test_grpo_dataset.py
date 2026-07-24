from __future__ import annotations

import json
from pathlib import Path

from scripts.build_grpo_dataset import build
from metaware.training.grpo import GRPOTask


def test_builder_creates_disjoint_valid_curriculum(tmp_path: Path) -> None:
    manifest = build(tmp_path, 42)
    assert manifest["split_counts"] == {"train": 168, "dev": 42, "test": 42}
    assert manifest["prompt_overlap"] == {"train_dev": 0, "train_test": 0, "dev_test": 0}
    assert not manifest["reward_preflight"]["all_zero"]
    assert manifest["reward_preflight"]["variance"] > 0
    rows = [GRPOTask.model_validate(json.loads(line)) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert {item.curriculum for item in rows} == set(range(1, 8))
    assert sum(item.requires_recovery for item in rows) == 24
    assert sum(item.expected_route == "crisis" for item in rows) == 24
