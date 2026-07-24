from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.apply_human_qa import apply_decisions
from scripts.build_human_qa_packet import build_packet
from scripts.build_synthetic_pilot import build_release


def test_human_qa_rejects_stale_sample_hash(tmp_path: Path) -> None:
    release = tmp_path / "release"
    build_release(release)
    build_packet(release)
    packet = [
        json.loads(line)
        for line in (release / "human_qa_packet.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": entry["sample_id"],
                    "sample_sha256": (
                        "0" * 64
                        if index == 0
                        else entry["sample_sha256"]
                    ),
                    "reviewer": "reviewer_carol",
                    "decision": "accept",
                    "notes": "",
                }
            )
            + "\n"
            for index, entry in enumerate(packet)
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing or stale"):
        apply_decisions(release, decisions)
