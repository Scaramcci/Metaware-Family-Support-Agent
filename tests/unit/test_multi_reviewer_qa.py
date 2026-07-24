from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.apply_human_qa import apply_decisions
from scripts.build_human_qa_packet import build_packet
from scripts.build_synthetic_pilot import build_release
from scripts.merge_human_qa_decisions import merge_decisions
from scripts.partition_human_qa_packet import partition_packet
from scripts.verify_synthetic_release import verify_release


def _read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _accept_batch(packet: Path, output: Path, reviewer: str) -> None:
    output.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": entry["sample_id"],
                    "sample_sha256": entry["sample_sha256"],
                    "reviewer": reviewer,
                    "decision": "accept",
                    "notes": "",
                },
                sort_keys=True,
            )
            + "\n"
            for entry in _read(packet)
        ),
        encoding="utf-8",
    )


def test_four_reviewer_partition_merge_apply_and_verify(tmp_path: Path) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    batches = tmp_path / "batches"
    manifest = partition_packet(
        release / "human_qa_packet.jsonl",
        batches,
        batches=4,
    )
    decision_paths = []
    for index in range(1, 5):
        packet = batches / f"qa_batch_{index:02d}.jsonl"
        decisions = batches / f"decisions_{index:02d}.jsonl"
        _accept_batch(packet, decisions, f"reviewer_{index:02d}")
        decision_paths.append(decisions)
    merged = tmp_path / "merged.jsonl"
    report = merge_decisions(
        release / "human_qa_packet.jsonl",
        decision_paths,
        merged,
    )
    apply_decisions(release, merged)
    verified = verify_release(release, require_human_complete=True)

    assert [item["count"] for item in manifest["batches"]] == [35, 35, 35, 35]
    assert report["merged_count"] == 140
    assert report["missing_count"] == 0
    assert report["duplicate_count"] == 0
    assert verified["release_ready_for_training"] is True


def test_merge_rejects_duplicate_and_missing_decisions(tmp_path: Path) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    packet = release / "human_qa_packet.jsonl"
    entries = _read(packet)
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _accept_batch(packet, first, "reviewer_one")
    second.write_text(first.read_text(encoding="utf-8").splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="duplicate decision"):
        merge_decisions(packet, [first, second], tmp_path / "merged.jsonl")

    half = len(entries) // 2
    first.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": entry["sample_id"],
                    "sample_sha256": entry["sample_sha256"],
                    "reviewer": "reviewer_one",
                    "decision": "accept",
                    "notes": "",
                }
            )
            + "\n"
            for entry in entries[:half]
        ),
        encoding="utf-8",
    )
    second.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        merge_decisions(packet, [first, second], tmp_path / "merged.jsonl")
