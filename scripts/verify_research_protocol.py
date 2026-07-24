from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any

from pydantic import ValidationError
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from metaware.evals.research_manifest import (  # noqa: E402
    ArtifactIndex,
    ConfirmatoryProtocol,
    ExploratoryBaselineSnapshot,
    ResearchRunManifest,
)

REQUIRED_DOCUMENTS = (
    "docs/research/PREREGISTRATION.md",
    "docs/research/PROJECT_EVOLUTION.md",
    "docs/research/LEGACY_MIGRATION_MANIFEST.md",
    "docs/research/AI_ASSISTANCE_DISCLOSURE.md",
    "docs/research/RELATED_WORK.md",
    "docs/research/references.bib",
    "docs/research/EXPERIMENT_LOG.md",
    "docs/research/GPU_USAGE_LOG.md",
)
TRAINING_ENTRYPOINTS = (
    "scripts/train_sft.py",
    "scripts/train_dpo.py",
    "scripts/train_grpo.py",
)


def verify(config_path: Path, root: Path = ROOT) -> dict[str, Any]:
    diagnostics: list[str] = []
    gates: dict[str, bool] = {}
    protocol: ConfirmatoryProtocol | None = None
    artifact_index: ArtifactIndex | None = None

    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        protocol = ConfirmatoryProtocol.model_validate(payload)
        gates["protocol_schema_valid"] = True
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        gates["protocol_schema_valid"] = False
        diagnostics.append(f"protocol: {exc}")

    try:
        artifact_payload = json.loads(
            (root / "artifacts/index.json").read_text(encoding="utf-8")
        )
        artifact_index = ArtifactIndex.model_validate(artifact_payload)
        gates["artifact_index_valid"] = True
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        gates["artifact_index_valid"] = False
        diagnostics.append(f"artifact index: {exc}")

    claim_matrix = root / "docs/release/CLAIM_EVIDENCE_MATRIX.md"
    artifact_links = set()
    if claim_matrix.is_file():
        for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", claim_matrix.read_text(encoding="utf-8")):
            relative = (claim_matrix.parent / target.split("#", 1)[0]).resolve()
            try:
                repository_path = relative.relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if repository_path.startswith("artifacts/"):
                artifact_links.add(repository_path)
    indexed_paths = {
        item.repository_path for item in artifact_index.artifacts
    } if artifact_index else set()
    missing_artifact_entries = sorted(artifact_links - indexed_paths)
    gates["historical_claim_artifacts_indexed"] = not missing_artifact_entries
    if missing_artifact_entries:
        diagnostics.append(
            "claim artifacts missing from index: " + ", ".join(missing_artifact_entries)
        )

    try:
        baseline_snapshot = ExploratoryBaselineSnapshot.model_validate(
            json.loads(
                (root / "reports/research/baseline_snapshot.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        gates["exploratory_baseline_snapshot_valid"] = bool(
            protocol and baseline_snapshot.source_commit == protocol.baseline_commit
        )
        if not gates["exploratory_baseline_snapshot_valid"]:
            diagnostics.append("baseline snapshot commit does not match protocol")
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        gates["exploratory_baseline_snapshot_valid"] = False
        diagnostics.append(f"baseline snapshot: {exc}")

    local_artifact_errors: list[str] = []
    if artifact_index:
        for entry in artifact_index.artifacts:
            artifact_path = root / entry.repository_path
            if not artifact_path.exists():
                continue
            if not artifact_path.is_file():
                local_artifact_errors.append(
                    f"{entry.repository_path}: expected a file"
                )
                continue
            actual_size = artifact_path.stat().st_size
            actual_hash = sha256(artifact_path.read_bytes()).hexdigest()
            if actual_size != entry.size_bytes or actual_hash != entry.sha256:
                local_artifact_errors.append(
                    f"{entry.repository_path}: size or SHA-256 mismatch"
                )
    gates["present_local_artifacts_match_index"] = not local_artifact_errors
    diagnostics.extend(local_artifact_errors)

    missing_docs = [name for name in REQUIRED_DOCUMENTS if not (root / name).is_file()]
    gates["required_documents_present"] = not missing_docs
    if missing_docs:
        diagnostics.append("missing documents: " + ", ".join(missing_docs))

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    gates["project_version_matches"] = bool(
        protocol and project["project"]["version"] == protocol.project_version
    )
    if not gates["project_version_matches"]:
        diagnostics.append("project version does not match protocol")

    baseline_is_ancestor = False
    if protocol:
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", protocol.baseline_commit, "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        baseline_is_ancestor = result.returncode == 0
    gates["baseline_commit_preserved"] = baseline_is_ancestor
    if not baseline_is_ancestor:
        diagnostics.append("baseline commit is not an ancestor of HEAD")

    sealed_root = root / "data/evals/sealed_v1"
    gates["sealed_content_absent"] = not sealed_root.exists()
    if sealed_root.exists():
        diagnostics.append("sealed-test content must remain outside the repository in A1")

    unsafe_training_files: list[str] = []
    for name in TRAINING_ENTRYPOINTS:
        text = (root / name).read_text(encoding="utf-8").lower()
        if "sealed_test" in text or "sealed-v1" in text or "sealed_v1" in text:
            unsafe_training_files.append(name)
    gates["training_entrypoints_do_not_reference_sealed_data"] = not unsafe_training_files
    if unsafe_training_files:
        diagnostics.append(
            "training entrypoints reference sealed data: "
            + ", ".join(unsafe_training_files)
        )

    manifest_errors: list[str] = []
    manifest_root = root / "reports/research/manifests"
    for path in sorted(manifest_root.glob("*.json")) if manifest_root.exists() else []:
        try:
            ResearchRunManifest.model_validate(
                json.loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            manifest_errors.append(f"{path.relative_to(root)}: {exc}")
    gates["tracked_run_manifests_valid"] = not manifest_errors
    diagnostics.extend(manifest_errors)

    return {
        "status": "RESEARCH_PROTOCOL_VERIFIED" if all(gates.values()) else "RESEARCH_PROTOCOL_REJECTED",
        "all_gates_pass": all(gates.values()),
        "config": str(config_path),
        "gates": gates,
        "diagnostics": diagnostics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate confirmatory research protocol and evidence boundaries.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/research/confirmatory_v1.yaml",
    )
    return parser.parse_args()


def main() -> None:
    report = verify(parse_args().config)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(0 if report["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
