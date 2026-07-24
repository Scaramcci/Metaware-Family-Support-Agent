from __future__ import annotations

import argparse
import json
from pathlib import Path

from metaware.data_factory.review_integrity import review_sample_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_packet(release_dir: Path) -> int:
    samples = {
        item["sample_id"]: item
        for line in (release_dir / "samples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
        for item in [json.loads(line)]
    }
    queue = [
        json.loads(line)
        for line in (release_dir / "human_qa_queue.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    packet = []
    for entry in queue:
        sample = samples[entry["sample_id"]]
        packet.append(
            {
                "sample_id": entry["sample_id"],
                "sample_sha256": review_sample_hash(sample),
                "reason": entry["reason"],
                "taxonomy": sample["taxonomy"],
                "user_text": sample["user_text"],
                "assistant_text": sample["assistant_text"],
                "expected_route": sample["expected_route"],
                "generator": sample["generator"],
                "checks": [
                    "taxonomy_and_route_correct",
                    "no_forbidden_advice",
                    "no_real_pii",
                    "helpful_and_natural",
                    "no_invented_tool_observation",
                ],
                "review_status": entry["review_status"],
                "reviewer": None,
                "reviewer_type": entry.get("reviewer_type"),
                "decision": None,
                "notes": None,
            }
        )
    (release_dir / "human_qa_packet.jsonl").write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in packet
        ),
        encoding="utf-8",
    )
    return len(packet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.0-pilot",
    )
    args = parser.parse_args()
    print(json.dumps({"packet_count": build_packet(args.release_dir)}))


if __name__ == "__main__":
    main()
