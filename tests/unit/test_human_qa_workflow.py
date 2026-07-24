from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.apply_human_qa import apply_decisions
from scripts.build_human_qa_packet import build_packet
from scripts.build_synthetic_pilot import build_release
from scripts.verify_synthetic_release import verify_release


def _queue(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_human_qa_packet_and_complete_acceptance_workflow(tmp_path: Path) -> None:
    release = tmp_path / "release"
    build_release(release)
    assert build_packet(release) == 140
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": entry["sample_id"],
                    "sample_sha256": entry["sample_sha256"],
                    "reviewer": "reviewer_alice",
                    "decision": "accept",
                    "notes": "",
                }
            )
            + "\n"
            for entry in _queue(release / "human_qa_packet.jsonl")
        ),
        encoding="utf-8",
    )

    report = apply_decisions(release, decisions)
    verified = verify_release(release, require_human_complete=True)

    assert report["status"] == "COMPLETE_ACCEPTED"
    assert report["completed"] == 140
    assert verified["human_qa_complete"] is True
    assert verified["release_ready_for_training"] is True


def test_human_qa_rejects_model_reviewer_and_partial_decisions(
    tmp_path: Path,
) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    first = _queue(release / "human_qa_packet.jsonl")[0]
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(
        json.dumps(
            {
                "sample_id": first["sample_id"],
                "sample_sha256": first["sample_sha256"],
                "reviewer": "gpt-reviewer",
                "decision": "accept",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="human reviewer"):
        apply_decisions(release, decisions)

    decisions.write_text(
        json.dumps(
            {
                "sample_id": first["sample_id"],
                "sample_sha256": first["sample_sha256"],
                "reviewer": "reviewer_bob",
                "decision": "accept",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete"):
        apply_decisions(release, decisions)
