from __future__ import annotations

import json
from pathlib import Path

from metaware.evals.research_manifest import (
    ArtifactIndex,
    ConfirmatoryProtocol,
    ExploratoryBaselineSnapshot,
)
import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_confirmatory_protocol_is_complete_and_preregistered() -> None:
    payload = yaml.safe_load(
        (ROOT / "configs/research/confirmatory_v1.yaml").read_text(encoding="utf-8")
    )
    protocol = ConfirmatoryProtocol.model_validate(payload)

    assert protocol.study_status == "PREREGISTERED"
    assert protocol.tier_a_seeds == [17, 42, 73]
    assert {item.hypothesis_id for item in protocol.hypotheses} == {
        "H1", "H2", "H3", "H4", "H5", "H6"
    }
    assert protocol.sealed_test.repository_content_status == "absent"
    assert protocol.human_evaluation.release_gate == "non_blocking"


def test_tracked_artifact_index_validates() -> None:
    payload = json.loads((ROOT / "artifacts/index.json").read_text(encoding="utf-8"))
    index = ArtifactIndex.model_validate(payload)
    assert index.artifacts[0].status == "local_only"


def test_every_historical_artifact_claim_is_indexed() -> None:
    import re

    claim_matrix = ROOT / "docs/release/CLAIM_EVIDENCE_MATRIX.md"
    targets = re.findall(
        r"\[[^]]+\]\(([^)]+)\)",
        claim_matrix.read_text(encoding="utf-8"),
    )
    claimed = {
        (claim_matrix.parent / target).resolve().relative_to(ROOT).as_posix()
        for target in targets
        if target.startswith("../../artifacts/")
    }
    payload = json.loads((ROOT / "artifacts/index.json").read_text(encoding="utf-8"))
    indexed = {item["repository_path"] for item in payload["artifacts"]}

    assert claimed == indexed


def test_exploratory_baseline_snapshot_is_frozen() -> None:
    payload = json.loads(
        (ROOT / "reports/research/baseline_snapshot.json").read_text(encoding="utf-8")
    )
    snapshot = ExploratoryBaselineSnapshot.model_validate(payload)

    assert snapshot.source_commit == "0f2c103bc4c263193086d5426159cbe81ad28782"
    assert snapshot.tests.collected == 257
    assert snapshot.evidence_classification == "exploratory_engineering_study"
