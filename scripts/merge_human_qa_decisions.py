from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.apply_human_qa import DECISIONS, NON_HUMAN_REVIEWER


def merge_decisions(
    packet_path: Path,
    decision_paths: list[Path],
    output_path: Path,
) -> dict:
    if len(decision_paths) < 2:
        raise ValueError("at least two decision files are required")
    packet = {
        entry["sample_id"]: entry for entry in _read_jsonl(packet_path)
    }
    merged: dict[str, dict] = {}
    source_files = []
    for path in decision_paths:
        content = path.read_bytes()
        entries = _read_jsonl(path)
        source_files.append(
            {
                "path": str(path),
                "count": len(entries),
                "sha256": sha256(content).hexdigest(),
            }
        )
        for entry in entries:
            sample_id = entry.get("sample_id")
            if sample_id in merged:
                raise ValueError(f"duplicate decision for sample: {sample_id}")
            expected = packet.get(sample_id)
            if expected is None:
                raise ValueError(f"unknown QA sample: {sample_id}")
            if entry.get("sample_sha256") != expected["sample_sha256"]:
                raise ValueError("decision sample hash is missing or stale")
            reviewer = str(entry.get("reviewer") or "").strip()
            if not reviewer or NON_HUMAN_REVIEWER.search(reviewer):
                raise ValueError("reviewer must be a stable human reviewer ID")
            decision = entry.get("decision")
            if decision not in DECISIONS:
                raise ValueError("invalid QA decision")
            notes = str(entry.get("notes") or "").strip()
            if decision != "accept" and not notes:
                raise ValueError("reject/revise decisions require notes")
            merged[sample_id] = {
                "sample_id": sample_id,
                "sample_sha256": entry["sample_sha256"],
                "reviewer": reviewer,
                "decision": decision,
                "notes": notes,
            }
    missing = set(packet) - set(merged)
    if missing:
        raise ValueError(f"merged decisions are incomplete: {len(missing)} missing")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(merged[sample_id], ensure_ascii=False, sort_keys=True)
            + "\n"
            for sample_id in sorted(merged)
        ),
        encoding="utf-8",
    )
    temporary.replace(output_path)
    report = {
        "schema_version": "1.0",
        "packet_count": len(packet),
        "merged_count": len(merged),
        "missing_count": 0,
        "duplicate_count": 0,
        "reviewer_counts": dict(
            Counter(entry["reviewer"] for entry in merged.values())
        ),
        "decision_counts": dict(
            Counter(entry["decision"] for entry in merged.values())
        ),
        "source_files": source_files,
        "output_sha256": sha256(output_path.read_bytes()).hexdigest(),
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            merge_decisions(args.packet, args.decisions, args.output),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
