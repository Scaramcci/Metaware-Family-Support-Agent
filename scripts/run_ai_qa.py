from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from metaware.data_factory.ai_review import review_row


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_REVIEWER_ID = "codex-ai-qa-v1"


def review_packet(packet_path: Path, output_path: Path) -> dict:
    packet = _read_jsonl(packet_path)
    decisions = []
    for row in packet:
        result = review_row(row)
        decisions.append(
            {
                "sample_id": row["sample_id"],
                "sample_sha256": row["sample_sha256"],
                "reviewer": AI_REVIEWER_ID,
                "reviewer_type": "ai",
                "review_policy": "user_authorized_ai",
                "decision": result.decision,
                "checks": result.checks,
                "notes": (
                    "AI-only QA; not human or professional review. "
                    + (
                        "All five configured checks passed."
                        if not result.findings
                        else "Needs correction: " + ", ".join(result.findings)
                    )
                ),
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in decisions
        ),
        encoding="utf-8",
    )
    return {
        "reviewer": AI_REVIEWER_ID,
        "reviewer_type": "ai",
        "review_policy": "user_authorized_ai",
        "reviewed": len(decisions),
        "decision_counts": dict(Counter(item["decision"] for item in decisions)),
    }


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
        default=(
            PROJECT_ROOT
            / "data/releases/metaware-sft-v0.1.1-ai-reviewed/human_qa_packet.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data/releases/metaware-sft-v0.1.1-ai-reviewed/ai_qa_decisions.jsonl"
        ),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            review_packet(args.packet, args.output),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
