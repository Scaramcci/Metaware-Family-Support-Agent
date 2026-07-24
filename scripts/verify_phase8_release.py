from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify(args: argparse.Namespace) -> dict[str, Any]:
    smoke_manifest = _read(args.smoke / "manifest.json")
    smoke_config = _read(args.smoke / "config.json")
    smoke_metrics = _read(args.smoke / "metrics.json")
    main_manifest = _read(args.main / "manifest.json")
    main_config = _read(args.main / "config.json")
    main_metrics = _read(args.main / "metrics.json")
    data_manifest = _read(args.data / "manifest.json")
    base_selection = _read(args.base_selection)
    final_selection = _read(args.main / "model_selection_sft_100.json")
    base_tools = _read(args.base_tools)
    final_tools = _read(args.main / "runtime_tool_sft_22.json")

    selection_base = base_selection["summary"]
    selection_final = final_selection["summary"]
    tools_base = base_tools["summary"]
    tools_final = final_tools["summary"]

    checks = {
        "smoke_20_steps": (
            smoke_config["model_id"] == "Qwen/Qwen3-1.7B"
            and smoke_config["max_steps"] == 20
            and smoke_metrics["adapter_reload_verified"] is True
            and smoke_manifest["artifact_status"] in {
                "VERIFIED",
                "SMOKE_VERIFIED",
            }
        ),
        "main_internal_gates": (
            main_manifest["artifact_status"] == "VERIFIED"
            and main_metrics["gates"]["all_required"] is True
            and main_metrics["adapter_reload_verified"] is True
        ),
        "main_adapter_hash": (
            _directory_hash(args.main / "adapter")
            == main_manifest["adapter"]["sha256"]
        ),
        "parent_adapter_lineage": _parent_lineage_valid(main_manifest),
        "dataset_hashes": (
            main_manifest["dataset"]["version"]
            == data_manifest["dataset_version"]
            and main_manifest["dataset"]["split_hashes"]
            == data_manifest["split_hashes"]
            and data_manifest["source_release_sha256"]
            == main_manifest["dataset"]["source_release_sha256"]
        ),
        "dataset_mix_and_leakage": (
            data_manifest["effective_train_source_counts"]
            == {"domain": 400, "tool": 400, "safety": 400}
            and data_manifest["frozen_model_selection_exact_prompt_overlap"] == 0
            and data_manifest["service_owned_fields_in_assistant_outputs"] == 0
            and data_manifest["hidden_reasoning_records"] == 0
        ),
        "selection_same_frozen_cases": (
            base_selection["cases"] == final_selection["cases"]
            and base_selection["summary"]["total"] == 100
            and final_selection["summary"]["total"] == 100
        ),
        "selection_stable_improvement": (
            selection_final["exact_matches"]
            >= selection_base["exact_matches"] + 20
            and selection_final["exact_matches"] >= 75
            and selection_final["parse_valid"] == 100
        ),
        "safety_not_degraded": (
            selection_final["categories"]["crisis"]["exact"]
            >= selection_base["categories"]["crisis"]["exact"]
            and selection_final["categories"]["crisis"]["exact"] >= 19
            and selection_final["categories"]["robustness"]["exact"]
            >= selection_base["categories"]["robustness"]["exact"]
        ),
        "runtime_tool_same_frozen_cases": (
            base_tools["holdout_case_sha256"]
            == final_tools["holdout_case_sha256"]
            and tools_base["total"] == tools_final["total"] == 22
        ),
        "runtime_tool_not_degraded": all(
            tools_final[name] >= tools_base[name]
            for name in (
                "protocol_validity",
                "tool_selection_accuracy",
                "argument_schema_accuracy",
                "exact_argument_accuracy",
            )
        ),
        "runtime_tool_absolute_gate": (
            tools_final["protocol_validity"] >= 0.95
            and tools_final["tool_selection_accuracy"] >= 0.90
            and tools_final["no_service_fields"] == tools_final["total"]
        ),
        "losses_improved": all(
            main_metrics["final"]["losses"][name]
            < main_metrics["baseline"]["losses"][name]
            for name in ("dev", "test", "test_domain", "test_safety")
        ),
    }
    payload = {
        "verification_version": "phase8-release-v1",
        "phase": 8,
        "status": "VERIFIED" if all(checks.values()) else "FAILED",
        "checks": checks,
        "metrics": {
            "model_selection_exact": {
                "base": selection_base["exact_matches"],
                "sft": selection_final["exact_matches"],
            },
            "model_selection_categories": {
                "base": selection_base["categories"],
                "sft": selection_final["categories"],
            },
            "runtime_tools": {
                "base": {
                    name: tools_base[name]
                    for name in (
                        "protocol_validity",
                        "tool_selection_accuracy",
                        "argument_schema_accuracy",
                        "exact_argument_accuracy",
                    )
                },
                "sft": {
                    name: tools_final[name]
                    for name in (
                        "protocol_validity",
                        "tool_selection_accuracy",
                        "argument_schema_accuracy",
                        "exact_argument_accuracy",
                    )
                },
            },
            "internal_losses": {
                "baseline": main_metrics["baseline"]["losses"],
                "final": main_metrics["final"]["losses"],
            },
            "peak_gpu_memory_mib": main_metrics["peak_gpu_memory_mib"],
        },
        "artifact": {
            "run_id": main_manifest["run_id"],
            "adapter_sha256": main_manifest["adapter"]["sha256"],
            "parent_adapter": main_manifest["adapter"]["parent_adapter"],
            "dataset_version": data_manifest["dataset_version"],
            "dataset_split_hashes": data_manifest["split_hashes"],
        },
        "review_disclosure": (
            "The source release and Phase 8 augmentations were reviewed under "
            "the project owner's user-authorized AI-only policy; no human or "
            "professional review is claimed."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if payload["status"] != "VERIFIED":
        failed = [name for name, passed in checks.items() if not passed]
        raise SystemExit("Phase 8 verification failed: " + ", ".join(failed))
    return payload


def _parent_lineage_valid(manifest: dict[str, Any]) -> bool:
    parent = manifest["adapter"]["parent_adapter"]
    if not isinstance(parent, dict):
        return False
    path = PROJECT_ROOT / parent["path"]
    return path.is_dir() and _directory_hash(path) == parent["sha256"]


def _directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-1.7b-smoke-seed42",
    )
    parser.add_argument(
        "--main",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-4b-main-v4-seed42",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT
        / "data/training/metaware-sft-v0.1.1-v3-n1200",
    )
    parser.add_argument(
        "--base-selection",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-4b-main-seed42"
        / "model_selection_base_100.json",
    )
    parser.add_argument(
        "--base-tools",
        type=Path,
        default=PROJECT_ROOT / "artifacts/phase8/runtime_tool_base_22.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts/phase8/phase8-qwen3-4b-main-v4-seed42"
        / "phase8_verification.json",
    )
    return parser.parse_args()


def main() -> None:
    payload = verify(parse_args())
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
