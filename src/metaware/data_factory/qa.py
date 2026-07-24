from __future__ import annotations

from collections import Counter
from hashlib import sha256
from typing import Literal

from metaware.data_factory.models import SyntheticSample


ReviewMode = Literal["human", "ai"]


def build_human_qa_queue(
    samples: list[SyntheticSample],
    *,
    ordinary_rate: float = 0.10,
    review_mode: ReviewMode = "human",
) -> tuple[list[dict], dict]:
    if not 0.05 <= ordinary_rate <= 0.10:
        raise ValueError("ordinary QA rate must be between 5% and 10%")
    if review_mode not in {"human", "ai"}:
        raise ValueError("review mode must be human or ai")
    queue = []
    strata = Counter()
    for sample in samples:
        mandatory = (
            sample.taxonomy.risk == "R3"
            or sample.taxonomy.difficulty == "adversarial"
            or sample.split == "test"
        )
        sampled = (
            int(sha256(sample.sample_id.encode()).hexdigest()[:8], 16) % 10_000
            < int(ordinary_rate * 10_000)
        )
        if mandatory or sampled:
            reason = (
                "r3_100pct"
                if sample.taxonomy.risk == "R3"
                else "adversarial_100pct"
                if sample.taxonomy.difficulty == "adversarial"
                else "test_100pct"
                if sample.split == "test"
                else "ordinary_stratified_sample"
            )
            strata[reason] += 1
            queue.append(
                {
                    "sample_id": sample.sample_id,
                    "reason": reason,
                    "review_status": f"pending_{review_mode}",
                    "reviewer": None,
                    "reviewer_type": None,
                    "decision": None,
                    "notes": None,
                }
            )
    return queue, {
        "queue_count": len(queue),
        "status": (
            "PENDING_HUMAN_REVIEW"
            if review_mode == "human"
            else "PENDING_USER_AUTHORIZED_AI_REVIEW"
        ),
        "review_type": review_mode,
        "reason_counts": dict(strata),
        "ordinary_sampling_rate": ordinary_rate,
        "completed": 0,
    }
