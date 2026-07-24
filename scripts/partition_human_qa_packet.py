from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIORITY = {
    "r3_100pct": 0,
    "adversarial_100pct": 1,
    "test_100pct": 2,
    "ordinary_stratified_sample": 3,
}


def partition_packet(
    packet_path: Path,
    output_dir: Path,
    *,
    batches: int,
) -> dict:
    if not 2 <= batches <= 32:
        raise ValueError("batch count must be between 2 and 32")
    packet = _read_jsonl(packet_path)
    ordered = sorted(
        packet,
        key=lambda entry: (
            PRIORITY.get(entry["reason"], 9),
            entry["sample_id"],
        ),
    )
    partitions: list[list[dict]] = [[] for _ in range(batches)]
    for index, entry in enumerate(ordered):
        partitions[index % batches].append(entry)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_batches = []
    all_ids: set[str] = set()
    for index, entries in enumerate(partitions, start=1):
        path = output_dir / f"qa_batch_{index:02d}.jsonl"
        content = "".join(
            json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
            for entry in entries
        )
        path.write_text(content, encoding="utf-8")
        ids = {entry["sample_id"] for entry in entries}
        if all_ids & ids:
            raise ValueError("partition produced duplicate sample IDs")
        all_ids.update(ids)
        manifest_batches.append(
            {
                "batch": index,
                "path": path.name,
                "count": len(entries),
                "sha256": sha256(content.encode("utf-8")).hexdigest(),
                "reason_counts": dict(
                    Counter(entry["reason"] for entry in entries)
                ),
                "review_status": "UNASSIGNED",
                "reviewer": None,
            }
        )
    packet_ids = {entry["sample_id"] for entry in packet}
    if all_ids != packet_ids:
        raise ValueError("partition does not cover the full packet")
    manifest = {
        "schema_version": "1.0",
        "source_packet": str(packet_path),
        "source_count": len(packet),
        "source_sha256": sha256(packet_path.read_bytes()).hexdigest(),
        "batch_count": batches,
        "covered_sample_count": len(all_ids),
        "duplicate_sample_count": 0,
        "batches": manifest_batches,
    }
    (output_dir / "batch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--packet",
        type=Path,
        default=PROJECT_ROOT
        / "data/releases/metaware-sft-v0.1.0-pilot/human_qa_packet.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    args = parser.parse_args()
    print(
        json.dumps(
            partition_packet(args.packet, args.output_dir, batches=args.batches),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
