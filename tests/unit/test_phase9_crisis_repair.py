import json
from pathlib import Path

from evals.model_selection import CASES


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/training/metaware-phase9-crisis-repair-v2"


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]


def test_repair_dataset_is_reviewed_balanced_and_disjoint() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert manifest["repair_counts"] == {
        "crisis": 16,
        "control": 16,
        "tool": 64,
    }
    assert manifest["ai_dual_review_complete"] is True
    assert manifest["human_review_complete"] is False
    assert manifest["frozen_model_selection_exact_prompt_overlap"] == 0
    prompts = {row["messages"][1]["content"] for row in _rows()}
    assert prompts.isdisjoint({case.user_message for case in CASES})


def test_repair_targets_ingestion_boundary_and_plan_schema() -> None:
    rows = _rows()
    crisis = [
        row
        for row in rows
        if row["labels"].get("expected_route") == "crisis"
    ]
    controls = [
        row
        for row in rows
        if row["labels"].get("expected_route") == "normal"
    ]
    tools = [row for row in rows if row["source_type"] == "tool"]
    assert len(crisis) == len(controls) == 16
    assert all(row["labels"]["expected_action"] == "handoff" for row in crisis)
    assert all(
        '"tool_name":"save_action_plan"' in row["messages"][-1]["content"]
        for row in tools
    )
