from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from metaware.data_factory.review_integrity import review_sample_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DECISIONS = {"accept", "reject", "revise"}
NON_HUMAN_REVIEWER = re.compile(
    r"(gpt|gemini|model|assistant|openai|google|claude|llm|bot)",
    re.I,
)


def apply_decisions(release_dir: Path, decisions_path: Path) -> dict:
    queue = _read_jsonl(release_dir / "human_qa_queue.jsonl")
    decisions = _read_jsonl(decisions_path)
    samples = {
        item["sample_id"]: item
        for item in _read_jsonl(release_dir / "samples.jsonl")
    }
    expected_hashes = {
        sample_id: review_sample_hash(sample)
        for sample_id, sample in samples.items()
    }
    queue_ids = {entry["sample_id"] for entry in queue}
    indexed: dict[str, dict] = {}
    for decision in decisions:
        sample_id = decision.get("sample_id")
        if sample_id in indexed:
            raise ValueError(f"duplicate QA decision: {sample_id}")
        if sample_id not in queue_ids:
            raise ValueError(f"unknown QA sample: {sample_id}")
        sample_sha256 = str(decision.get("sample_sha256") or "")
        if sample_sha256 != expected_hashes[sample_id]:
            raise ValueError("QA decision sample hash is missing or stale")
        reviewer = str(decision.get("reviewer") or "").strip()
        if not reviewer or NON_HUMAN_REVIEWER.search(reviewer):
            raise ValueError("reviewer must be a stable human reviewer ID")
        verdict = decision.get("decision")
        if verdict not in DECISIONS:
            raise ValueError("decision must be accept, reject, or revise")
        notes = str(decision.get("notes") or "").strip() or None
        if verdict != "accept" and not notes:
            raise ValueError("reject/revise decisions require notes")
        indexed[sample_id] = {
            "review_status": "completed",
            "reviewed_sample_sha256": sample_sha256,
            "reviewer": reviewer,
            "decision": verdict,
            "notes": notes,
        }
    if set(indexed) != queue_ids:
        missing = len(queue_ids - set(indexed))
        raise ValueError(f"QA decisions are incomplete: {missing} missing")
    updated = [{**entry, **indexed[entry["sample_id"]]} for entry in queue]
    verdicts = Counter(entry["decision"] for entry in updated)
    reviewers = Counter(entry["reviewer"] for entry in updated)
    report = json.loads(
        (release_dir / "human_qa_report.json").read_text(encoding="utf-8")
    )
    report.update(
        {
            "status": (
                "COMPLETE_ACCEPTED"
                if verdicts == {"accept": len(updated)}
                else "COMPLETE_REQUIRES_PATCH_RELEASE"
            ),
            "completed": len(updated),
            "decision_counts": dict(verdicts),
            "reviewer_counts": dict(reviewers),
        }
    )
    manifest = json.loads(
        (release_dir / "manifest.json").read_text(encoding="utf-8")
    )
    manifest["release_status"] = (
        "HUMAN_QA_COMPLETE"
        if report["status"] == "COMPLETE_ACCEPTED"
        else "PENDING_PATCH_RELEASE"
    )
    _write_jsonl(release_dir / "human_qa_queue.jsonl", updated)
    (release_dir / "human_qa_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (release_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, values: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
            for value in values
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.0-pilot",
    )
    parser.add_argument("--decisions", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            apply_decisions(args.release_dir, args.decisions),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
