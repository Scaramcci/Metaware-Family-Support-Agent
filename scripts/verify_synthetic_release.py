from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from metaware.data_factory.models import SyntheticSample
from metaware.data_factory.quality import leakage_report
from metaware.data_factory.review_integrity import review_sample_hash
from metaware.data_factory.trajectory import ToolTrajectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify_release(
    directory: Path,
    *,
    require_human_complete: bool = False,
    require_review_complete: bool = False,
) -> dict:
    samples = [
        SyntheticSample.model_validate_json(line)
        for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trajectories = [
        ToolTrajectory.model_validate_json(line)
        for line in (directory / "tool_trajectories.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    qa_entries = [
        json.loads(line)
        for line in (directory / "human_qa_queue.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    qa_report = json.loads(
        (directory / "human_qa_report.json").read_text(encoding="utf-8")
    )
    payload = "\n".join(
        sample.model_dump_json()
        for sample in sorted(samples, key=lambda item: item.sample_id)
    )
    computed_hash = sha256(payload.encode()).hexdigest()
    if computed_hash != manifest["sha256"]:
        raise ValueError("sample manifest hash mismatch")
    if len(samples) != manifest["sample_count"]:
        raise ValueError("sample count mismatch")
    if len(trajectories) != manifest["trajectory_count"]:
        raise ValueError("trajectory count mismatch")
    leakage = leakage_report(samples)
    if any(
        leakage[key] != 0
        for key in ("group_overlap", "exact_text_overlap", "source_overlap")
    ):
        raise ValueError("release contains split leakage")
    sample_ids = {sample.sample_id for sample in samples}
    qa_ids = {entry["sample_id"] for entry in qa_entries}
    if not qa_ids <= sample_ids:
        raise ValueError("QA queue references an unknown sample")
    mandatory = {
        sample.sample_id
        for sample in samples
        if sample.taxonomy.risk == "R3"
        or sample.taxonomy.difficulty == "adversarial"
        or sample.split == "test"
    }
    if not mandatory <= qa_ids:
        raise ValueError("mandatory QA coverage is incomplete")

    samples_by_id = {sample.sample_id: sample for sample in samples}

    def valid_entry(entry: dict) -> bool:
        return bool(
            entry.get("review_status") == "completed"
            and entry.get("reviewer")
            and entry.get("decision") in {"accept", "reject", "revise"}
            and entry.get("reviewed_sample_sha256")
            == review_sample_hash(
                samples_by_id[entry["sample_id"]].model_dump(mode="json")
            )
        )

    valid_entries = [entry for entry in qa_entries if valid_entry(entry)]
    completed = len(valid_entries)
    human_completed = sum(
        entry.get("reviewer_type") in {None, "human"} for entry in valid_entries
    )
    ai_completed = sum(
        entry.get("reviewer_type") == "ai"
        and entry.get("review_policy") == "user_authorized_ai"
        for entry in valid_entries
    )
    all_accepted = all(entry.get("decision") == "accept" for entry in qa_entries)
    human_complete = (
        human_completed == len(qa_entries)
        and human_completed > 0
        and all_accepted
        and manifest.get("release_status") == "HUMAN_QA_COMPLETE"
    )
    ai_complete = (
        ai_completed == len(qa_entries)
        and ai_completed > 0
        and all_accepted
        and manifest.get("review_policy") == "user_authorized_ai"
        and manifest.get("review_type") == "ai"
        and manifest.get("release_status") == "AI_QA_COMPLETE"
    )
    if ai_complete:
        authorization_path = directory / "review_authorization.json"
        if not authorization_path.exists():
            raise ValueError("AI QA authorization record is missing")
        authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
        if (
            authorization.get("review_type") != "ai"
            or authorization.get("review_policy") != "user_authorized_ai"
        ):
            raise ValueError("AI QA authorization record is invalid")
        manifest_qa = manifest.get("qa", {})
        if int(manifest_qa.get("completed", -1)) != ai_completed:
            raise ValueError("manifest QA state does not match queue state")
        validation = json.loads(
            (directory / "validation_report.json").read_text(encoding="utf-8")
        )
        if validation.get("release_gate") != "AI_QA_COMPLETE":
            raise ValueError("validation report gate does not match AI QA state")
        dataset_card = (directory / "DATASET_CARD.md").read_text(encoding="utf-8")
        if "AI QA COMPLETE" not in dataset_card or "not performed" not in dataset_card:
            raise ValueError("Dataset Card does not disclose completed AI-only QA")
    review_complete = human_complete or ai_complete
    if require_human_complete and not human_complete:
        raise ValueError("human QA is incomplete")
    if require_review_complete and not review_complete:
        raise ValueError("configured QA review is incomplete")
    if int(qa_report["completed"]) != completed:
        raise ValueError("QA report does not match queue state")
    return {
        "sample_schema_valid": len(samples),
        "trajectory_schema_valid": len(trajectories),
        "manifest_hash_valid": True,
        "mandatory_qa_coverage": 1.0,
        "review_policy": manifest.get("review_policy", "human"),
        "qa_completed": completed,
        "qa_required": len(qa_entries),
        "human_qa_completed": human_completed,
        "human_qa_complete": human_complete,
        "ai_qa_completed": ai_completed,
        "ai_qa_complete": ai_complete,
        "review_complete": review_complete,
        "release_ready_for_training": review_complete,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.0-pilot",
    )
    parser.add_argument("--require-human-complete", action="store_true")
    parser.add_argument("--require-review-complete", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify_release(
                args.release_dir,
                require_human_complete=args.require_human_complete,
                require_review_complete=args.require_review_complete,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
