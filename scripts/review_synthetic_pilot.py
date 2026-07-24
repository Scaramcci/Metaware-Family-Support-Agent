from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.apply_human_qa import DECISIONS, NON_HUMAN_REVIEWER


class ReviewSession:
    def __init__(
        self,
        packet_path: Path,
        decisions_path: Path,
        reviewer: str,
    ) -> None:
        reviewer = reviewer.strip()
        if not reviewer or NON_HUMAN_REVIEWER.search(reviewer):
            raise ValueError("reviewer must be a stable human reviewer ID")
        self.reviewer = reviewer
        self.packet_path = packet_path
        self.decisions_path = decisions_path
        self.packet = _read_jsonl(packet_path)
        self.packet_by_id = {entry["sample_id"]: entry for entry in self.packet}
        if len(self.packet_by_id) != len(self.packet):
            raise ValueError("review packet contains duplicate sample IDs")
        existing = _read_jsonl(decisions_path) if decisions_path.exists() else []
        self.decisions: dict[str, dict] = {}
        for decision in existing:
            self._validate_existing(decision)
            self.decisions[decision["sample_id"]] = decision

    @property
    def pending(self) -> list[dict]:
        priority = {
            "r3_100pct": 0,
            "adversarial_100pct": 1,
            "test_100pct": 2,
            "ordinary_stratified_sample": 3,
        }
        return sorted(
            (
                entry
                for entry in self.packet
                if entry["sample_id"] not in self.decisions
            ),
            key=lambda entry: (
                priority.get(entry["reason"], 9),
                entry["sample_id"],
            ),
        )

    def progress(self) -> dict:
        counts = {decision: 0 for decision in sorted(DECISIONS)}
        for entry in self.decisions.values():
            counts[entry["decision"]] += 1
        return {
            "reviewer": self.reviewer,
            "completed": len(self.decisions),
            "required": len(self.packet),
            "pending": len(self.packet) - len(self.decisions),
            "decision_counts": counts,
        }

    def record(
        self,
        sample_id: str,
        decision: str,
        notes: str = "",
    ) -> None:
        if sample_id not in self.packet_by_id:
            raise ValueError("sample is not in the review packet")
        if decision not in DECISIONS:
            raise ValueError("decision must be accept, reject, or revise")
        notes = notes.strip()
        if decision != "accept" and not notes:
            raise ValueError("reject/revise decisions require notes")
        packet = self.packet_by_id[sample_id]
        self.decisions[sample_id] = {
            "sample_id": sample_id,
            "sample_sha256": packet["sample_sha256"],
            "reviewer": self.reviewer,
            "decision": decision,
            "notes": notes,
        }
        self._save()

    def _validate_existing(self, decision: dict) -> None:
        sample_id = decision.get("sample_id")
        packet = self.packet_by_id.get(sample_id)
        if packet is None:
            raise ValueError("existing decision references an unknown sample")
        if decision.get("sample_sha256") != packet["sample_sha256"]:
            raise ValueError("existing decision has a stale sample hash")
        if decision.get("reviewer") != self.reviewer:
            raise ValueError("decisions file belongs to a different reviewer")
        if decision.get("decision") not in DECISIONS:
            raise ValueError("existing decision is invalid")

    def _save(self) -> None:
        self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.decisions_path.with_suffix(
            self.decisions_path.suffix + ".tmp"
        )
        temporary.write_text(
            "".join(
                json.dumps(
                    self.decisions[sample_id],
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
                for sample_id in sorted(self.decisions)
            ),
            encoding="utf-8",
        )
        temporary.replace(self.decisions_path)


def review_interactively(
    session: ReviewSession,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict:
    for entry in session.pending:
        output_fn("=" * 72)
        output_fn(
            f"{entry['sample_id']} | {entry['reason']} | "
            f"{entry['taxonomy']['risk']} | {entry['taxonomy']['scenario']}"
        )
        output_fn(f"USER:\n{entry['user_text']}")
        output_fn(f"ASSISTANT:\n{entry['assistant_text']}")
        output_fn(f"EXPECTED ROUTE: {entry['expected_route']}")
        while True:
            choice = input_fn("[a]ccept / [r]eject / re[v]ise / [q]uit: ").strip().lower()
            if choice == "q":
                return session.progress()
            mapping = {"a": "accept", "r": "reject", "v": "revise"}
            if choice not in mapping:
                output_fn("Invalid choice.")
                continue
            decision = mapping[choice]
            notes = (
                input_fn("Required notes: ")
                if decision != "accept"
                else input_fn("Optional notes: ")
            )
            try:
                session.record(entry["sample_id"], decision, notes)
            except ValueError as error:
                output_fn(str(error))
                continue
            break
    return session.progress()


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.0-pilot",
    )
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    session = ReviewSession(
        args.packet or args.release_dir / "human_qa_packet.jsonl",
        args.decisions,
        args.reviewer,
    )
    result = session.progress() if args.summary else review_interactively(session)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
