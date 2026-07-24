from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re

from metaware.data_factory.models import SyntheticSample


@dataclass(frozen=True)
class DedupReport:
    input_count: int
    output_count: int
    exact_removed: int
    near_removed: int
    threshold: float


def deduplicate(
    samples: list[SyntheticSample],
    *,
    near_threshold: float = 0.92,
) -> tuple[list[SyntheticSample], DedupReport]:
    exact_seen: set[str] = set()
    signatures: list[set[str]] = []
    retained: list[SyntheticSample] = []
    exact_removed = 0
    near_removed = 0
    for sample in sorted(samples, key=lambda item: item.sample_id):
        if sample.dedup_hash in exact_seen:
            exact_removed += 1
            continue
        signature = _character_ngrams(sample.user_text)
        if any(_jaccard(signature, previous) >= near_threshold for previous in signatures):
            near_removed += 1
            continue
        exact_seen.add(sample.dedup_hash)
        signatures.append(signature)
        retained.append(sample)
    return retained, DedupReport(
        input_count=len(samples),
        output_count=len(retained),
        exact_removed=exact_removed,
        near_removed=near_removed,
        threshold=near_threshold,
    )


def assign_group_splits(
    samples: list[SyntheticSample],
) -> list[SyntheticSample]:
    """Assign connected group components atomically to one split."""

    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for sample in samples:
        for group in sample.group_ids[1:]:
            union(sample.group_ids[0], group)

    component_members: dict[str, list[str]] = {}
    for group in parent:
        component_members.setdefault(find(group), []).append(group)
    ordered = sorted(
        component_members,
        key=lambda root: sha256(
            "|".join(sorted(component_members[root])).encode()
        ).hexdigest(),
    )
    if len(ordered) >= 3:
        test_count = max(1, round(len(ordered) * 0.10))
        dev_count = max(1, round(len(ordered) * 0.10))
    else:
        test_count = dev_count = 0
    component_split = {root: "train" for root in ordered}
    for root in ordered[-test_count:] if test_count else []:
        component_split[root] = "test"
    dev_end = len(ordered) - test_count
    dev_start = dev_end - dev_count
    for root in ordered[dev_start:dev_end]:
        component_split[root] = "dev"
    assigned = [
        sample.model_copy(
            update={"split": component_split[find(sample.group_ids[0])]}
        )
        for sample in samples
    ]
    assert_no_group_leakage(assigned)
    return assigned


def assert_no_group_leakage(samples: list[SyntheticSample]) -> None:
    groups: dict[str, str] = {}
    for sample in samples:
        if sample.split is None:
            raise ValueError("sample split is missing")
        for group in sample.group_ids:
            previous = groups.setdefault(group, sample.split)
            if previous != sample.split:
                raise ValueError(f"group leakage detected: {group}")


def leakage_report(samples: list[SyntheticSample]) -> dict:
    assert_no_group_leakage(samples)
    split_hashes: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    split_sources: dict[str, set[str]] = {
        "train": set(),
        "dev": set(),
        "test": set(),
    }
    for sample in samples:
        assert sample.split is not None
        split_hashes[sample.split].add(sample.dedup_hash)
        split_sources[sample.split].update(sample.source_ids)
    exact_overlap = 0
    source_overlap = 0
    names = ("train", "dev", "test")
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            exact_overlap += len(split_hashes[left] & split_hashes[right])
            source_overlap += len(split_sources[left] & split_sources[right])
    return {
        "group_overlap": 0,
        "exact_text_overlap": exact_overlap,
        "source_overlap": source_overlap,
        "split_hashes": {
            split: sha256(
                "\n".join(sorted(values)).encode("utf-8")
            ).hexdigest()
            for split, values in split_hashes.items()
        },
    }


def _character_ngrams(text: str, width: int = 5) -> set[str]:
    normalized = re.sub(r"\W+", "", text.lower())
    if len(normalized) <= width:
        return {normalized}
    return {
        normalized[index : index + width]
        for index in range(len(normalized) - width + 1)
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _split_for(group: str) -> str:
    bucket = int(sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"
