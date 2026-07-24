from __future__ import annotations

from copy import deepcopy
import pytest
from pydantic import ValidationError

from metaware.evals.research_manifest import ResearchRunManifest

HASH = "a" * 64


def _manifest() -> dict:
    return {
        "schema_version": "1.0",
        "run_id": "confirmatory-t3-seed42",
        "created_at": "2026-07-24T12:00:00Z",
        "status": "RUNNING",
        "purpose": "training",
        "treatment": "T3",
        "operation": "dpo",
        "git": {"commit_sha": HASH, "dirty": False},
        "command": ["python", "scripts/train_dpo.py", "--seed", "42"],
        "seed": 42,
        "model": {
            "model_id": "Qwen/Qwen3-1.7B",
            "revision": "revision-1",
            "model_sha256": None,
            "tokenizer_sha256": HASH,
            "chat_template_sha256": HASH,
        },
        "parent": {
            "run_id": "confirmatory-t2-seed42",
            "treatment": "T2",
            "artifact_kind": "adapter",
            "artifact_sha256": HASH,
        },
        "datasets": [
            {
                "dataset_id": "metaware-dpo-v1",
                "version": "1.0.0",
                "role": "train",
                "manifest_sha256": HASH,
                "content_sha256": HASH,
                "path": "data/research/dpo/train.jsonl",
                "access": "available",
            }
        ],
        "environment": {
            "python": "3.12.3",
            "platform": "Linux",
            "packages_sha256": HASH,
        },
        "outputs": [],
        "decision_reason": "Training is in progress.",
    }


def test_research_manifest_accepts_exact_dpo_lineage() -> None:
    manifest = ResearchRunManifest.model_validate(_manifest())
    assert manifest.parent is not None
    assert manifest.parent.treatment == "T2"


@pytest.mark.parametrize(
    ("field", "value"),
    [("operation", "sft_repair"), ("treatment", "T4")],
)
def test_research_manifest_rejects_mislabeled_pure_stage(field: str, value: str) -> None:
    payload = _manifest()
    payload[field] = value
    with pytest.raises(ValidationError):
        ResearchRunManifest.model_validate(payload)


def test_training_manifest_rejects_sealed_test_reference() -> None:
    payload = _manifest()
    payload["datasets"][0].update(
        {"role": "sealed_test", "path": None, "access": "withheld"}
    )
    with pytest.raises(ValidationError, match="sealed test is forbidden"):
        ResearchRunManifest.model_validate(payload)


def test_training_command_rejects_disguised_sealed_path() -> None:
    payload = _manifest()
    payload["command"].extend(["--data-dir", "data/evals/sealed_v1"])
    with pytest.raises(ValidationError, match="command references sealed"):
        ResearchRunManifest.model_validate(payload)


def test_accepted_manifest_requires_hashed_outputs() -> None:
    payload = deepcopy(_manifest())
    payload["status"] = "ACCEPTED"
    with pytest.raises(ValidationError, match="accepted runs require"):
        ResearchRunManifest.model_validate(payload)
