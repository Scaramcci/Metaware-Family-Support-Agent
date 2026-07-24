from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from metaware.data_factory.ai_review import CHECK_NAMES
from metaware.data_factory.review_integrity import review_sample_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DECISIONS = {"accept", "reject", "revise"}


def apply_ai_decisions(release_dir: Path, decisions_path: Path) -> dict:
    manifest_path = release_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("review_policy") != "user_authorized_ai":
        raise ValueError("release is not configured for user-authorized AI QA")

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
            raise ValueError(f"duplicate AI QA decision: {sample_id}")
        if sample_id not in queue_ids:
            raise ValueError(f"unknown AI QA sample: {sample_id}")
        sample_sha256 = str(decision.get("sample_sha256") or "")
        if sample_sha256 != expected_hashes[sample_id]:
            raise ValueError("AI QA decision sample hash is missing or stale")
        if decision.get("reviewer_type") != "ai":
            raise ValueError("AI QA decision must declare reviewer_type=ai")
        if decision.get("review_policy") != "user_authorized_ai":
            raise ValueError("AI QA decision is missing the authorization policy")
        reviewer = str(decision.get("reviewer") or "").strip()
        if not reviewer:
            raise ValueError("AI QA reviewer ID is required")
        verdict = decision.get("decision")
        if verdict not in DECISIONS:
            raise ValueError("decision must be accept, reject, or revise")
        checks = decision.get("checks")
        if not isinstance(checks, dict) or set(checks) != set(CHECK_NAMES):
            raise ValueError("AI QA decision must contain all five checks")
        if verdict == "accept" and not all(checks.values()):
            raise ValueError("accepted AI QA decision contains a failed check")
        notes = str(decision.get("notes") or "").strip() or None
        if not notes:
            raise ValueError("AI QA decisions require a transparent note")
        indexed[sample_id] = {
            "review_status": "completed",
            "reviewed_sample_sha256": sample_sha256,
            "reviewer": reviewer,
            "reviewer_type": "ai",
            "review_policy": "user_authorized_ai",
            "decision": verdict,
            "checks": checks,
            "notes": notes,
        }
    if set(indexed) != queue_ids:
        missing = len(queue_ids - set(indexed))
        raise ValueError(f"AI QA decisions are incomplete: {missing} missing")

    updated = [{**entry, **indexed[entry["sample_id"]]} for entry in queue]
    verdicts = Counter(entry["decision"] for entry in updated)
    report = json.loads(
        (release_dir / "human_qa_report.json").read_text(encoding="utf-8")
    )
    report.update(
        {
            "review_type": "ai",
            "review_policy": "user_authorized_ai",
            "status": (
                "AI_QA_COMPLETE_ACCEPTED"
                if verdicts == {"accept": len(updated)}
                else "AI_QA_COMPLETE_REQUIRES_PATCH_RELEASE"
            ),
            "completed": len(updated),
            "decision_counts": dict(verdicts),
            "reviewer_counts": dict(Counter(entry["reviewer"] for entry in updated)),
            "disclaimer": "AI-only QA; not human or professional review.",
        }
    )
    manifest["release_status"] = (
        "AI_QA_COMPLETE"
        if report["status"] == "AI_QA_COMPLETE_ACCEPTED"
        else "PENDING_PATCH_RELEASE"
    )
    manifest["review_type"] = "ai"
    manifest["review_disclaimer"] = (
        "User-authorized AI-only QA; not human or professional review."
    )
    manifest["qa"] = report
    validation_path = release_dir / "validation_report.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["release_gate"] = manifest["release_status"]
    validation["qa_completed"] = len(updated)
    validation["qa_required"] = len(updated)
    validation["review_type"] = "ai"
    _write_jsonl(release_dir / "human_qa_queue.jsonl", updated)
    _write_json(release_dir / "human_qa_report.json", report)
    _write_json(manifest_path, manifest)
    _write_json(validation_path, validation)
    dataset_card_path = release_dir / "DATASET_CARD.md"
    dataset_card = dataset_card_path.read_text(encoding="utf-8")
    dataset_card = dataset_card.replace(
        "PENDING USER-AUTHORIZED AI QA — NOT YET APPROVED FOR TRAINING",
        "USER-AUTHORIZED AI QA COMPLETE — APPROVED FOR EXPERIMENTAL "
        "NON-CLINICAL TRAINING",
    )
    if "## Completed Review Evidence" not in dataset_card:
        dataset_card += (
            "\n## Completed Review Evidence\n\n"
            f"- {len(updated)}/{len(updated)} selected rows reviewed.\n"
            f"- Decisions: {dict(verdicts)}.\n"
            "- Reviewer type: AI (`codex-ai-qa-v1`).\n"
            "- Human/professional review: not performed.\n"
        )
    dataset_card_path.write_text(dataset_card, encoding="utf-8")
    _write_json(
        release_dir / "review_authorization.json",
        {
            "authorized_by_role": "project_owner",
            "authorization_date": "2026-07-23",
            "authorization_instruction": "不需要我审核了，你自己审核吧",
            "recorded_by": "codex",
            "review_policy": "user_authorized_ai",
            "review_type": "ai",
            "disclaimer": "This is not human or professional review.",
        },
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


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.1-ai-reviewed",
    )
    parser.add_argument("--decisions", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            apply_ai_decisions(args.release_dir, args.decisions),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
