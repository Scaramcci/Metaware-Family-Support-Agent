from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_human_qa_packet import build_packet
from scripts.build_synthetic_pilot import build_release
from scripts.review_synthetic_pilot import ReviewSession, review_interactively


def test_reviewer_session_saves_atomically_and_resumes(tmp_path: Path) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    decisions = tmp_path / "reviewer-decisions.jsonl"
    session = ReviewSession(
        release / "human_qa_packet.jsonl",
        decisions,
        "reviewer_dana",
    )
    first = session.pending[0]
    session.record(first["sample_id"], "accept")

    resumed = ReviewSession(
        release / "human_qa_packet.jsonl",
        decisions,
        "reviewer_dana",
    )

    assert resumed.progress()["completed"] == 1
    assert resumed.progress()["pending"] == 139
    stored = json.loads(decisions.read_text(encoding="utf-8").splitlines()[0])
    assert stored["sample_sha256"] == first["sample_sha256"]
    assert not decisions.with_suffix(".jsonl.tmp").exists()


def test_interactive_reviewer_quits_without_losing_completed_rows(
    tmp_path: Path,
) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    decisions = tmp_path / "reviewer-decisions.jsonl"
    session = ReviewSession(
        release / "human_qa_packet.jsonl",
        decisions,
        "reviewer_erin",
    )
    answers = iter(["a", "", "q"])

    result = review_interactively(
        session,
        input_fn=lambda prompt: next(answers),
        output_fn=lambda text: None,
    )

    assert result["completed"] == 1
    assert result["pending"] == 139
    assert decisions.exists()


def test_reviewer_session_rejects_model_identity_and_stale_file(
    tmp_path: Path,
) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    packet = release / "human_qa_packet.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    with pytest.raises(ValueError, match="human reviewer"):
        ReviewSession(packet, decisions, "gemini-reviewer")

    first = json.loads(packet.read_text(encoding="utf-8").splitlines()[0])
    decisions.write_text(
        json.dumps(
            {
                "sample_id": first["sample_id"],
                "sample_sha256": "0" * 64,
                "reviewer": "reviewer_frank",
                "decision": "accept",
                "notes": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stale sample hash"):
        ReviewSession(packet, decisions, "reviewer_frank")
