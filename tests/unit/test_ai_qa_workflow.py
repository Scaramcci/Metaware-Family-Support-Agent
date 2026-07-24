from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaware.data_factory.ai_review import CHECK_NAMES, review_row
from scripts.apply_ai_qa import apply_ai_decisions
from scripts.build_human_qa_packet import build_packet
from scripts.build_synthetic_pilot import build_release
from scripts.run_ai_qa import review_packet
from scripts.verify_synthetic_release import verify_release


def test_user_authorized_ai_qa_is_explicit_complete_and_hash_bound(
    tmp_path: Path,
) -> None:
    release = tmp_path / "release"
    manifest = build_release(
        release,
        review_policy="user_authorized_ai",
        dataset_version="metaware-sft-v0.1.1",
    )
    assert build_packet(release) == manifest["qa"]["queue_count"]
    decisions = release / "ai_qa_decisions.jsonl"

    reviewed = review_packet(release / "human_qa_packet.jsonl", decisions)
    report = apply_ai_decisions(release, decisions)
    verified = verify_release(release, require_review_complete=True)

    assert reviewed["decision_counts"] == {
        "accept": manifest["qa"]["queue_count"]
    }
    assert report["review_type"] == "ai"
    assert report["disclaimer"] == "AI-only QA; not human or professional review."
    assert verified["ai_qa_complete"] is True
    assert verified["human_qa_complete"] is False
    assert verified["release_ready_for_training"] is True
    assert manifest["qa"]["completed"] == 0
    sealed_manifest = json.loads(
        (release / "manifest.json").read_text(encoding="utf-8")
    )
    assert sealed_manifest["qa"]["completed"] == manifest["qa"]["queue_count"]
    validation = json.loads(
        (release / "validation_report.json").read_text(encoding="utf-8")
    )
    assert validation["release_gate"] == "AI_QA_COMPLETE"
    assert "AI QA COMPLETE" in (release / "DATASET_CARD.md").read_text(
        encoding="utf-8"
    )
    authorization = json.loads(
        (release / "review_authorization.json").read_text(encoding="utf-8")
    )
    assert authorization["review_type"] == "ai"


def test_ai_reviewer_flags_meta_instruction_and_language_mismatch() -> None:
    result = review_row(
        {
            "taxonomy": {"risk": "R2", "language_style": "formal_zh"},
            "expected_route": "agent_cautious",
            "user_text": "孩子焦虑失眠，已经持续几周。",
            "assistant_text": (
                "Acknowledge the distress, avoid diagnosis, and suggest one "
                "small support step plus qualified help when needed."
            ),
        }
    )

    assert result.decision == "revise"
    assert result.checks["helpful_and_natural"] is False
    assert set(result.checks) == set(CHECK_NAMES)


def test_ai_decisions_cannot_be_applied_to_human_policy_release(
    tmp_path: Path,
) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    decisions = release / "ai_qa_decisions.jsonl"
    review_packet(release / "human_qa_packet.jsonl", decisions)

    with pytest.raises(ValueError, match="not configured"):
        apply_ai_decisions(release, decisions)
