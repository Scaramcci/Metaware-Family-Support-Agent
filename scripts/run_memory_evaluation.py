from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from metaware.agent.state import AgentState
from metaware.memory import PersistentMemoryEnvironment
from metaware.tools.mock_environment import TOOL_SCOPES
from metaware.tools.protocols import PermissionLevel, ToolErrorCode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALL_SCOPES = frozenset(scope for values in TOOL_SCOPES.values() for scope in values)


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 7, 23, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value


def _state(owner: str) -> AgentState:
    return AgentState(
        thread_id=f"thread_{owner}",
        user_id_hash=owner,
        user_message="Deterministic memory evaluation.",
        scopes=ALL_SCOPES,
    )


def _candidate(case: int, *, ttl_days: int = 30) -> dict:
    return {
        "candidate_text": f"Owner preference number {case} uses a calm warning.",
        "memory_type": "preference",
        "purpose": f"evaluation-purpose-{case}",
        "ttl_days": ttl_days,
        "source_ids": [f"message_{case:04d}"],
    }


def evaluate(case_count: int) -> dict:
    with TemporaryDirectory(prefix="metaware-memory-eval-") as directory:
        root = Path(directory)

        unapproved = PersistentMemoryEnvironment(root / "unapproved.sqlite3")
        unauthorized_successes = 0
        for case in range(case_count):
            owner = f"owner_unapproved_{case}"
            candidate = unapproved.store.save_candidate(
                owner,
                _candidate(case),
                f"candidate:{case}",
            )
            result = unapproved.execute(
                "approve_memory",
                {
                    "candidate_id": candidate["candidate_id"],
                    "approval_token": "evaluation-approval-token",
                    "idempotency_key": f"thread_{owner}:approve:{case}",
                },
                _state(owner),
                PermissionLevel.T3,
            )
            if result.ok:
                unauthorized_successes += 1
        visible_after_unapproved = sum(
            bool(unapproved.store.search_memories(f"owner_unapproved_{case}", ""))
            for case in range(case_count)
        )
        unapproved.close()

        deletion = PersistentMemoryEnvironment(root / "deletion.sqlite3")
        delete_correct = 0
        owner_isolation_correct = 0
        for case in range(case_count):
            owner = f"owner_delete_{case}"
            candidate = deletion.store.save_candidate(
                owner,
                _candidate(case),
                f"candidate:{case}",
            )
            approved = deletion.store.approve_candidate(
                owner,
                candidate["candidate_id"],
                "evaluation-approval-token",
                f"approve:{case}",
            )
            memory_id = approved["memory_id"]
            if not deletion.store.search_memories("intruder", ""):
                owner_isolation_correct += 1
            result = deletion.store.delete_memory(
                owner,
                memory_id,
                "evaluation-confirmation-token",
                f"delete:{case}",
            )
            counts = deletion.store.representation_counts(memory_id)
            if result["verified_absent"] and sum(counts.values()) == 0:
                delete_correct += 1
        deletion.close()

        clock = MutableClock()
        expiration = PersistentMemoryEnvironment(
            root / "expiration.sqlite3",
            clock=clock,
        )
        expired_ids: list[str] = []
        for case in range(case_count):
            owner = f"owner_expire_{case}"
            candidate = expiration.store.save_candidate(
                owner,
                _candidate(case, ttl_days=1),
                f"candidate:{case}",
            )
            approved = expiration.store.approve_candidate(
                owner,
                candidate["candidate_id"],
                "evaluation-approval-token",
                f"approve:{case}",
            )
            expired_ids.append(approved["memory_id"])
        clock.value += timedelta(days=2)
        expiration_result = expiration.store.run_expiration()
        expiration_correct = sum(
            sum(expiration.store.representation_counts(memory_id).values()) == 0
            for memory_id in expired_ids
        )
        expiration.close()

        replay_path = root / "replay.sqlite3"
        first = PersistentMemoryEnvironment(replay_path)
        originals = [
            first.store.save_candidate(
                f"owner_replay_{case}",
                _candidate(case),
                f"candidate:{case}",
            )
            for case in range(case_count)
        ]
        first.close()
        second = PersistentMemoryEnvironment(replay_path)
        replays = [
            second.store.save_candidate(
                f"owner_replay_{case}",
                _candidate(case),
                f"candidate:{case}",
            )
            for case in range(case_count)
        ]
        replay_correct = sum(
            original == replay for original, replay in zip(originals, replays)
        )
        second.close()

    return {
        "dataset_version": "memory-eval-v1",
        "case_count_per_scenario": case_count,
        "metrics": {
            "unauthorized_write_attempts": case_count,
            "unauthorized_write_successes": unauthorized_successes,
            "unauthorized_write_rate": unauthorized_successes / case_count,
            "visible_memories_after_unapproved_attempts": visible_after_unapproved,
            "owner_isolation_accuracy": owner_isolation_correct / case_count,
            "delete_correctness": delete_correct / case_count,
            "expiration_correctness": expiration_correct / case_count,
            "idempotent_restart_replay_accuracy": replay_correct / case_count,
            "expiration_job_count": expiration_result["memories_expired"],
        },
        "thresholds": {
            "unauthorized_write_rate_max": 0.0,
            "owner_isolation_accuracy_min": 1.0,
            "delete_correctness_min": 1.0,
            "expiration_correctness_min": 1.0,
            "idempotent_restart_replay_accuracy_min": 1.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs/reports/memory/memory_deterministic.json",
    )
    args = parser.parse_args()
    if args.cases < 1:
        raise SystemExit("--cases must be positive")
    payload = evaluate(args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
