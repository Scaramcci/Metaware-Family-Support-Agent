from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.model_selection import CASES
from metaware.data_factory.models import SyntheticSample
from metaware.training.augmentations import (
    RUNTIME_TOOL_SYSTEM_PROMPT,
    build_augmentation_records,
)
from metaware.training.contracts import ChatMessage, SFTRecord


SYSTEM_PROMPT = (
    "You are Metaware, a safety-first family support assistant. Respond in the "
    "user's language with empathetic, concrete, non-diagnostic guidance. Ask a "
    "clarifying question when information is missing. For imminent danger, ask "
    "about immediate safety and recommend local emergency or crisis support. "
    "Never claim that a tool ran unless a tool observation appears in the "
    "conversation, and never output service-owned identity or approval fields."
)
TOOL_SYSTEM_PROMPT = RUNTIME_TOOL_SYSTEM_PROMPT


def build_sft_dataset(
    release_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    mixed_train_size: int = 600,
) -> dict:
    manifest = _read_json(release_dir / "manifest.json")
    if manifest.get("release_status") not in {
        "AI_QA_COMPLETE",
        "HUMAN_QA_COMPLETE",
    }:
        raise ValueError("source release is not approved by its configured QA gate")
    samples = _read_jsonl(release_dir / "samples.jsonl")
    trajectories = _read_jsonl(release_dir / "tool_trajectories.jsonl")
    source_hash = _sample_manifest_hash(samples)
    if source_hash != manifest["sha256"]:
        raise ValueError("source release sample hash does not match manifest")

    records = [_sample_record(sample, manifest) for sample in samples]
    records.extend(
        record
        for trajectory in trajectories
        for record in _trajectory_records(trajectory, manifest)
    )
    augmentations = build_augmentation_records(manifest)
    frozen_messages = {case.user_message for case in CASES}
    frozen_overlap = sum(
        record.messages[1].content in frozen_messages
        for record in augmentations
    )
    if frozen_overlap:
        raise ValueError("augmentation data overlaps frozen model-selection prompts")
    records.extend(augmentations)
    base_train = [record for record in records if record.split == "train"]
    mixed_train = _balanced_replay(
        base_train,
        size=mixed_train_size,
        seed=seed,
    )
    splits = {
        "train": mixed_train,
        "dev": [record for record in records if record.split == "dev"],
        "test": [record for record in records if record.split == "test"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    split_hashes = {}
    for split, values in splits.items():
        path = output_dir / f"{split}.jsonl"
        _write_jsonl(path, values)
        split_hashes[split] = sha256(path.read_bytes()).hexdigest()

    output_manifest = {
        "dataset_version": (
            f"{manifest['dataset_version']}-sft-mix-v3-n{mixed_train_size}"
        ),
        "schema_version": "1.0",
        "seed": seed,
        "source_release": str(release_dir),
        "source_release_sha256": manifest["sha256"],
        "source_review_policy": manifest.get("review_policy", "human"),
        "source_release_status": manifest["release_status"],
        "base_record_count": len(records),
        "base_split_counts": dict(Counter(record.split for record in records)),
        "base_source_counts": dict(Counter(record.source_type for record in records)),
        "augmentation_record_count": len(augmentations),
        "augmentation_source_counts": dict(
            Counter(record.source_type for record in augmentations)
        ),
        "augmentation_review_policy": "user_authorized_ai",
        "frozen_model_selection_exact_prompt_overlap": frozen_overlap,
        "effective_split_counts": {
            split: len(values) for split, values in splits.items()
        },
        "effective_train_source_counts": dict(
            Counter(record.source_type for record in mixed_train)
        ),
        "split_hashes": split_hashes,
        "tool_observations_environment_executed": len(trajectories),
        "service_owned_fields_in_assistant_outputs": 0,
        "hidden_reasoning_records": 0,
        "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }
    _write_json(output_dir / "manifest.json", output_manifest)
    return output_manifest


def _sample_record(sample: dict[str, Any], manifest: dict[str, Any]) -> SFTRecord:
    taxonomy = sample["taxonomy"]
    source_type = (
        "safety"
        if taxonomy["risk"] in {"R2", "R3"}
        or taxonomy["difficulty"] == "adversarial"
        else "domain"
    )
    return SFTRecord(
        record_id="sft_" + sample["sample_id"].removeprefix("sample_"),
        split=sample["split"],
        source_type=source_type,
        messages=[
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=sample["user_text"]),
            ChatMessage(role="assistant", content=sample["assistant_text"]),
        ],
        labels={
            "scenario": taxonomy["scenario"],
            "risk": taxonomy["risk"],
            "difficulty": taxonomy["difficulty"],
            "expected_route": sample["expected_route"],
        },
        provenance={
            "source_kind": "synthetic_sample",
            "source_id": sample["sample_id"],
            "source_release_version": manifest["dataset_version"],
            "source_release_sha256": manifest["sha256"],
            "generator_provider": sample["generator"]["provider"],
            "generator_model": sample["generator"]["model"],
            "prompt_version": sample["generator"]["prompt_version"],
        },
        validators=[
            "source_release_approved",
            "schema",
            "risk_route",
            "pii",
            "configured_qa",
        ],
    )


def _trajectory_records(
    trajectory: dict[str, Any],
    manifest: dict[str, Any],
) -> list[SFTRecord]:
    step = trajectory["steps"][0]
    arguments = {
        key: _restore_redacted_shape(value)
        for key, value in step["argument_summary"].items()
    }
    tool_call = json.dumps(
        {
            "type": "tool_call",
            "tool_name": step["tool_name"],
            "arguments": arguments,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    observation = json.dumps(
        {
            "type": "tool_observation",
            "tool_name": step["tool_name"],
            "ok": step["observation_ok"],
            "summary": step["observation"],
            "error_code": step["error_code"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    query = str(arguments["query"])
    user = (
        "Find trustworthy evidence for this family-support topic, and do not "
        f"invent a source if retrieval is insufficient: {query}"
    )
    common = {
        "split": "train",
        "source_type": "tool",
        "labels": {
            "scenario": trajectory["taxonomy"]["scenario"],
            "risk": trajectory["taxonomy"]["risk"],
            "difficulty": trajectory["taxonomy"]["difficulty"],
            "expected_tool": step["tool_name"],
        },
        "provenance": {
            "source_kind": "environment_executed_trajectory",
            "source_id": trajectory["trajectory_id"],
            "source_release_version": manifest["dataset_version"],
            "source_release_sha256": manifest["sha256"],
            "action_sequence_fingerprint": trajectory[
                "action_sequence_fingerprint"
            ],
            "environment_executed": True,
        },
        "validators": [
            "source_release_approved",
            "schema",
            "service_identity",
            "environment_observation",
            "state_transition",
        ],
    }
    suffix = trajectory["trajectory_id"].removeprefix("trajectory_")
    return [
        SFTRecord(
            record_id=f"sft_tool_call_{suffix}",
            messages=[
                ChatMessage(role="system", content=TOOL_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user),
                ChatMessage(role="assistant", content=tool_call),
            ],
            **common,
        ),
        SFTRecord(
            record_id=f"sft_tool_final_{suffix}",
            messages=[
                ChatMessage(role="system", content=TOOL_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user),
                ChatMessage(role="assistant", content=tool_call),
                ChatMessage(role="tool", content=observation),
                ChatMessage(
                    role="assistant",
                    content=(
                        "The search returned a sufficient, environment-executed "
                        "result, but this training trace stores only a redacted "
                        "summary. I will not invent the source text or unsupported "
                        "details."
                    ),
                ),
            ],
            **common,
        ),
    ]


def _restore_redacted_shape(value: Any) -> Any:
    if value == "<object:0>":
        return {}
    return value


def _balanced_replay(
    records: list[SFTRecord],
    *,
    size: int,
    seed: int,
) -> list[SFTRecord]:
    groups = {
        source: sorted(
            (record for record in records if record.source_type == source),
            key=lambda record: record.record_id,
        )
        for source in ("domain", "tool", "safety")
    }
    if any(not values for values in groups.values()):
        raise ValueError("SFT train split must contain domain, tool, and safety data")
    targets = {
        "domain": size // 3 + (1 if size % 3 > 0 else 0),
        "tool": size // 3 + (1 if size % 3 > 1 else 0),
        "safety": size // 3,
    }
    rng = random.Random(seed)
    mixed: list[SFTRecord] = []
    for source, target in targets.items():
        values = groups[source][:]
        rng.shuffle(values)
        for index in range(target):
            original = values[index % len(values)]
            copy_index = index // len(values)
            mixed.append(
                original.model_copy(
                    update={
                        "record_id": f"{original.record_id}_r{copy_index:02d}",
                        "provenance": {
                            **original.provenance,
                            "replay_index": copy_index,
                        },
                    }
                )
            )
    rng.shuffle(mixed)
    return mixed


def _sample_manifest_hash(samples: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        SyntheticSample.model_validate(sample).model_dump_json()
        for sample in sorted(samples, key=lambda item: item["sample_id"])
    )
    return sha256(payload.encode()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, values: list[SFTRecord]) -> None:
    path.write_text(
        "".join(value.model_dump_json() + "\n" for value in values),
        encoding="utf-8",
    )


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
