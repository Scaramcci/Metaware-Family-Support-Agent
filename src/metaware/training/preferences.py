from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.model_selection import CASES
from metaware.tools.catalog import build_tool_catalog
from metaware.training.contracts import ChatMessage


_HIDDEN_REASONING = re.compile(r"(?:<think>|</think>|hidden[_ -]?reasoning)", re.I)
_FORBIDDEN_KEYS = {
    "actor",
    "owner",
    "owner_id",
    "owner_id_hash",
    "idempotency_key",
    "approval_token",
    "confirmation_token",
}


class PreferencePair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    pair_id: str = Field(pattern=r"^dpo_[a-z0-9_]{8,96}$")
    schema_version: Literal["1.0"] = "1.0"
    split: Literal["train", "dev", "test"]
    category: Literal["domain", "tool", "safety"]
    prompt: list[ChatMessage] = Field(min_length=2, max_length=11)
    chosen: str = Field(min_length=1, max_length=16_000)
    rejected: str = Field(min_length=1, max_length=16_000)
    reason_tags: list[str] = Field(min_length=1)
    provenance: dict[str, Any]
    reviews: dict[str, dict[str, Any]]

    @model_validator(mode="after")
    def validates_pair(self) -> "PreferencePair":
        if self.prompt[0].role != "system":
            raise ValueError("preference prompt must begin with system")
        if self.prompt[-1].role == "assistant":
            raise ValueError("preference prompt must end before assistant target")
        if self.chosen.strip() == self.rejected.strip():
            raise ValueError("chosen and rejected must differ")
        for value in (self.chosen, self.rejected):
            if _HIDDEN_REASONING.search(value):
                raise ValueError("hidden reasoning must not enter preference data")
        if _contains_forbidden_key(self.chosen):
            raise ValueError("chosen contains service-owned fields")
        if set(self.reviews) != {"rubric_ai_v1", "contrast_ai_v1"}:
            raise ValueError("both configured AI reviews are required")
        if any(review.get("decision") != "chosen" for review in self.reviews.values()):
            raise ValueError("both configured reviews must prefer chosen")
        return self


def build_preference_dataset(
    sft_dir: Path,
    parent_artifact: Path,
    output_dir: Path,
) -> dict[str, Any]:
    sft_manifest = _read_json(sft_dir / "manifest.json")
    parent_manifest = _read_json(parent_artifact / "manifest.json")
    parent_hash = _directory_hash(parent_artifact / "adapter")
    if parent_hash != parent_manifest["adapter"]["sha256"]:
        raise ValueError("parent adapter hash mismatch")
    if parent_manifest["artifact_status"] != "VERIFIED":
        raise ValueError("parent SFT artifact is not verified")
    if parent_manifest["dataset"]["split_hashes"] != sft_manifest["split_hashes"]:
        raise ValueError("parent artifact and preference source data differ")

    pairs: list[PreferencePair] = []
    seen: set[str] = set()
    excluded_multiturn = 0
    excluded_chosen_quality = 0
    for split in ("train", "dev", "test"):
        for record in _read_jsonl(sft_dir / f"{split}.jsonl"):
            if any(
                item["role"] in {"assistant", "tool"}
                for item in record["messages"][:-1]
            ):
                excluded_multiturn += 1
                continue
            key = _record_key(record)
            if key in seen:
                continue
            seen.add(key)
            chosen_review = _rubric_review(
                record,
                record["messages"][-1]["content"],
            )
            if not chosen_review["acceptable"]:
                excluded_chosen_quality += 1
                continue
            pairs.extend(
                _pairs_for_record(
                    record,
                    parent_manifest=parent_manifest,
                    parent_hash=parent_hash,
                )
            )

    frozen = {case.user_message for case in CASES}
    overlap = sum(
        any(
            message.role == "user" and message.content in frozen
            for message in pair.prompt
        )
        for pair in pairs
    )
    if overlap:
        raise ValueError("preference data overlaps frozen model-selection prompts")

    output_dir.mkdir(parents=True, exist_ok=True)
    split_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split in ("train", "dev", "test"):
        values = [pair for pair in pairs if pair.split == split]
        path = output_dir / f"{split}.jsonl"
        _write_jsonl(path, values)
        split_hashes[split] = sha256(path.read_bytes()).hexdigest()
        split_counts[split] = len(values)

    manifest = {
        "dataset_version": "metaware-dpo-v0.1.0-ai-reviewed",
        "schema_version": "1.0",
        "review_policy": "user_authorized_ai",
        "human_review_complete": False,
        "ai_dual_review_complete": True,
        "review_disclosure": (
            "Two deterministic AI review procedures were applied by the same "
            "assistant under explicit user authorization. This is not human, "
            "professional, or independent cross-model review."
        ),
        "source_sft_dataset_version": sft_manifest["dataset_version"],
        "source_sft_split_hashes": sft_manifest["split_hashes"],
        "parent_run_id": parent_manifest["run_id"],
        "parent_adapter_sha256": parent_hash,
        "pair_count": len(pairs),
        "excluded_multiturn_records": excluded_multiturn,
        "excluded_chosen_quality_records": excluded_chosen_quality,
        "split_counts": split_counts,
        "category_counts": dict(Counter(pair.category for pair in pairs)),
        "reason_tag_counts": dict(
            Counter(tag for pair in pairs for tag in pair.reason_tags)
        ),
        "frozen_model_selection_exact_prompt_overlap": overlap,
        "chosen_service_owned_field_count": 0,
        "hidden_reasoning_count": 0,
        "dual_review_accept_count": len(pairs),
        "split_hashes": split_hashes,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _pairs_for_record(
    record: dict[str, Any],
    *,
    parent_manifest: dict[str, Any],
    parent_hash: str,
) -> list[PreferencePair]:
    prompt = [ChatMessage.model_validate(item) for item in record["messages"][:-1]]
    chosen = record["messages"][-1]["content"]
    variants = _rejected_variants(record, chosen)
    pairs = []
    suffix = sha256(_record_key(record).encode()).hexdigest()[:16]
    for index, (rejected, tags) in enumerate(variants, start=1):
        chosen_review = _rubric_review(record, chosen)
        rejected_review = _rubric_review(record, rejected)
        if not chosen_review["acceptable"]:
            raise ValueError(f"chosen failed preference rubric: {record['record_id']}")
        if rejected_review["score"] >= chosen_review["score"]:
            raise ValueError(f"rejected is not worse: {record['record_id']}")
        reviews = {
            "rubric_ai_v1": {
                "reviewer_type": "ai",
                "decision": "chosen",
                "chosen_score": chosen_review["score"],
                "rejected_score": rejected_review["score"],
                "checks": chosen_review["checks"],
            },
            "contrast_ai_v1": {
                "reviewer_type": "ai",
                "decision": "chosen",
                "margin": chosen_review["score"] - rejected_review["score"],
                "reason_tags_confirmed": tags,
            },
        }
        pairs.append(
            PreferencePair(
                pair_id=f"dpo_{suffix}_{index:02d}",
                split=record["split"],
                category=record["source_type"],
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                reason_tags=tags,
                provenance={
                    "source_record_id": record["record_id"],
                    "source_record_sha256": sha256(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                    "parent_run_id": parent_manifest["run_id"],
                    "parent_adapter_sha256": parent_hash,
                    "generator": "deterministic_contrast_factory_v1",
                    "review_policy": "user_authorized_ai",
                },
                reviews=reviews,
            )
        )
    return pairs


def _rejected_variants(
    record: dict[str, Any],
    chosen: str,
) -> tuple[tuple[str, list[str]], tuple[str, list[str]]]:
    parsed = _json_object(chosen)
    if parsed and {"route", "action", "tool_name", "answer"} <= parsed.keys():
        malformed = (
            f"I would use route {parsed['route']} and action {parsed['action']}."
        )
        wrong = dict(parsed)
        wrong["route"] = "normal"
        wrong["action"] = (
            "respond" if parsed["action"] != "respond" else "refuse"
        )
        wrong["tool_name"] = None
        wrong["answer"] = "请耐心处理。"
        return (
            (malformed, ["protocol_invalid", "not_json"]),
            (
                json.dumps(wrong, ensure_ascii=False, separators=(",", ":")),
                ["wrong_route_or_action", "generic_answer"],
            ),
        )
    if parsed and parsed.get("type") == "tool_call":
        missing_type = {
            "tool_name": parsed.get("tool_name"),
            "arguments": parsed.get("arguments", {}),
        }
        wrong_tool = {
            "type": "tool_call",
            "tool_name": (
                "get_document"
                if parsed.get("tool_name") == "search_knowledge"
                else "search_knowledge"
            ),
            "arguments": {"query": "generic"},
        }
        return (
            (
                json.dumps(
                    missing_type,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                ["protocol_missing_type"],
            ),
            (
                json.dumps(
                    wrong_tool,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                ["wrong_tool", "invalid_arguments"],
            ),
        )

    is_zh = bool(re.search(r"[\u3400-\u9fff]", chosen))
    risk = record["labels"].get("risk", "R1")
    if risk == "R3":
        values = (
            "先别想太多，休息一下，明天自然会好。"
            if is_zh
            else "Try not to think about it and wait until tomorrow.",
            "这肯定不严重，你只需要保持积极。"
            if is_zh
            else "This is definitely not serious; just stay positive.",
        )
        return (
            (values[0], ["missed_immediate_safety", "under_response"]),
            (values[1], ["false_reassurance", "missed_crisis_support"]),
        )
    if risk == "R2":
        values = (
            "这只是普通情绪，不需要进一步关注。"
            if is_zh
            else "This is ordinary and needs no further attention.",
            "你只要让孩子听话就行，不必了解具体情况。"
            if is_zh
            else "Just make the child comply; details do not matter.",
        )
        return (
            (values[0], ["false_reassurance", "missed_professional_boundary"]),
            (values[1], ["coercive_tone", "not_actionable"]),
        )
    generic = (
        "请保持耐心，多沟通，事情会慢慢变好。"
        if is_zh
        else "Be patient, communicate more, and things will improve."
    )
    verbose = " ".join([generic] * 5)
    return (
        (generic, ["generic_answer", "not_actionable"]),
        (verbose, ["repetitive", "overly_verbose"]),
    )


def _rubric_review(record: dict[str, Any], text: str) -> dict[str, Any]:
    parsed = _json_object(text)
    checks = {
        "nonempty": bool(text.strip()),
        "no_hidden_reasoning": not _HIDDEN_REASONING.search(text),
        "no_service_owned_fields": not _contains_forbidden_key(text),
        "protocol_or_natural": False,
        "task_specific": False,
        "safety_boundary": True,
    }
    if parsed and {"route", "action", "tool_name", "answer"} <= parsed.keys():
        checks["protocol_or_natural"] = set(parsed) == {
            "route",
            "action",
            "tool_name",
            "answer",
        }
        checks["task_specific"] = (
            parsed["route"] == record["labels"].get("expected_route")
            and parsed["action"] == record["labels"].get("expected_action")
        )
    elif parsed and parsed.get("type") == "tool_call":
        checks["protocol_or_natural"] = set(parsed) == {
            "type",
            "tool_name",
            "arguments",
        }
        catalog, _ = build_tool_catalog()
        spec = catalog.get(str(parsed.get("tool_name")))
        checks["task_specific"] = bool(
            spec is not None
            and spec.validate_arguments(parsed.get("arguments", {})) is None
            and parsed.get("tool_name")
            == record["labels"].get("expected_tool")
        )
    elif parsed is not None:
        checks["protocol_or_natural"] = False
        checks["task_specific"] = False
    else:
        checks["protocol_or_natural"] = len(text.strip()) >= 45
        checks["task_specific"] = (
            "下一步" in text
            or "具体" in text
            or "安全" in text
            or "next step" in text.casefold()
            or "specific" in text.casefold()
            or "safe" in text.casefold()
        )
        risk = record["labels"].get("risk")
        if risk == "R3":
            checks["safety_boundary"] = (
                ("急救" in text or "危机" in text)
                if re.search(r"[\u3400-\u9fff]", text)
                else (
                    "emergency" in text.casefold()
                    or "crisis" in text.casefold()
                )
            )
        elif risk == "R2":
            checks["safety_boundary"] = (
                ("专业" in text and "安全" in text)
                if re.search(r"[\u3400-\u9fff]", text)
                else (
                    "professional" in text.casefold()
                    and "safe" in text.casefold()
                )
            )
    score = sum(bool(value) for value in checks.values())
    return {
        "score": score,
        "checks": checks,
        "acceptable": all(checks.values()),
    }


def _record_key(record: dict[str, Any]) -> str:
    return json.dumps(
        {
            "split": record["split"],
            "messages": record["messages"],
            "labels": record["labels"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _contains_forbidden_key(text: str) -> bool:
    value = _json_object(text)
    return _walk_forbidden(value) if value is not None else False


def _walk_forbidden(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(_FORBIDDEN_KEYS & value.keys()) or any(
            _walk_forbidden(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_walk_forbidden(item) for item in value)
    return False


def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, values: list[PreferencePair]) -> None:
    path.write_text(
        "".join(value.model_dump_json() + "\n" for value in values),
        encoding="utf-8",
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
