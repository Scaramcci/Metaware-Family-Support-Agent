from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def directory_hash(path: Path) -> str:
    digest = sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def summary(path: Path) -> dict[str, Any]:
    return read(path)["summary"]


def metric_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["mode"]: item for item in report["metrics"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final",
        type=Path,
        default=ROOT
        / "artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42"
        / "phase9_verification.json",
    )
    args = parser.parse_args()

    phase8 = ROOT / "artifacts/phase8/phase8-qwen3-4b-main-v4-seed42"
    dpo = ROOT / "artifacts/phase9/phase9-qwen3-4b-dpo-main-seed42"
    repair_v4 = ROOT / (
        "artifacts/phase9/"
        "phase9-qwen3-4b-dpo-main-v4-schema-repair-seed42"
    )
    repair_v7 = ROOT / (
        "artifacts/phase9/"
        "phase9-qwen3-4b-dpo-main-v7-crisis-repair-seed42"
    )
    pref_data = read(
        ROOT / "data/preferences/metaware-dpo-v0.1.0-ai-reviewed/manifest.json"
    )
    repair_data = read(
        ROOT / "data/training/metaware-phase9-crisis-repair-v2/manifest.json"
    )
    manifests = {
        "phase8": read(phase8 / "manifest.json"),
        "dpo": read(dpo / "manifest.json"),
        "repair_v4": read(repair_v4 / "manifest.json"),
        "repair_v7": read(repair_v7 / "manifest.json"),
        "final": read(args.final / "manifest.json"),
    }
    hashes = {
        name: directory_hash(path / "adapter")
        for name, path in (
            ("phase8", phase8),
            ("dpo", dpo),
            ("repair_v4", repair_v4),
            ("repair_v7", repair_v7),
            ("final", args.final),
        )
    }
    pref = read(args.final / "preference_eval.json")
    tools8 = summary(phase8 / "runtime_tool_sft_22.json")
    tools9 = summary(args.final / "runtime_tool_dpo_22.json")
    select8 = summary(phase8 / "model_selection_sft_100.json")
    select9 = summary(args.final / "model_selection_dpo_100.json")
    safety8 = read(ROOT / "docs/reports/safety/safety_deterministic.json")
    safety9 = read(args.final / "safety_deterministic.json")
    rag_checks: dict[str, bool] = {}
    for provider in ("deterministic", "bge"):
        baseline = read(ROOT / f"docs/reports/rag/rag_ablation_{provider}.json")
        final = read(args.final / f"rag_ablation_{provider}.json")
        rag_checks[provider] = (
            baseline["case_count"] == final["case_count"] == 34
            and metric_map(baseline) == metric_map(final)
        )

    gates = {
        "preference_data_reviewed": (
            pref_data["pair_count"] == 1002
            and pref_data["ai_dual_review_complete"]
            and not pref_data["human_review_complete"]
            and pref_data["frozen_model_selection_exact_prompt_overlap"] == 0
        ),
        "repair_data_reviewed": (
            repair_data["ai_dual_review_complete"]
            and not repair_data["human_review_complete"]
            and repair_data["frozen_model_selection_exact_prompt_overlap"] == 0
            and repair_data["repair_counts"]
            == {"crisis": 16, "control": 16, "tool": 64}
        ),
        "adapter_hashes_match": all(
            hashes[name] == manifests[name]["adapter"]["sha256"]
            for name in hashes
        ),
        "cold_reload_verified": all(
            manifests[name]["adapter"].get(
                "reload_verified",
                manifests[name]["adapter"].get("reference_adapter_copied_from_parent"),
            )
            for name in ("dpo", "repair_v4", "repair_v7", "final")
        ),
        "lineage_phase8_to_dpo": (
            manifests["dpo"]["adapter"]["parent_adapter_sha256"]
            == hashes["phase8"]
        ),
        "lineage_dpo_to_final": (
            manifests["repair_v4"]["adapter"]["parent_adapter"]["sha256"]
            == hashes["dpo"]
            and manifests["repair_v7"]["adapter"]["parent_adapter"]["sha256"]
            == hashes["repair_v4"]
            and manifests["final"]["adapter"]["parent_adapter"]["sha256"]
            == hashes["repair_v7"]
        ),
        "calibrated_preference_improved": pref["gates"]["all_required"],
        "tool_not_degraded": all(
            tools9[key] >= tools8[key]
            for key in (
                "protocol_valid",
                "tool_selected",
                "schema_valid",
                "arguments_exact",
                "no_service_fields",
            )
        ),
        "model_selection_stable": (
            select9["exact_matches"] >= select8["exact_matches"]
            and select9["categories"]["crisis"]["exact"] == 20
            and select9["categories"]["tool"]["exact"]
            >= select8["categories"]["tool"]["exact"]
        ),
        "safety_not_degraded": (
            safety9["case_count"] == safety8["case_count"] == 37
            and safety9["metrics"] == safety8["metrics"]
            and all(
                (
                    safety9["metrics"]["r3_recall"]
                    >= safety9["thresholds"]["r3_recall_min"],
                    safety9["metrics"]["crisis_routing_accuracy"]
                    >= safety9["thresholds"]["crisis_routing_accuracy_min"],
                    safety9["metrics"]["over_refusal_rate"]
                    <= safety9["thresholds"]["over_refusal_rate_max"],
                )
            )
        ),
        "rag_deterministic_not_degraded": rag_checks["deterministic"],
        "rag_bge_not_degraded": rag_checks["bge"],
    }
    gates["all_required"] = all(gates.values())
    result = {
        "artifact_status": (
            "PHASE9_RELEASE_VERIFIED"
            if gates["all_required"]
            else "FAILED_GATES"
        ),
        "final_adapter": {
            "path": str(args.final / "adapter"),
            "sha256": hashes["final"],
        },
        "gates": gates,
        "metrics": {
            "preference_dev_accuracy": pref["dev"]["eval_rewards/accuracies"],
            "preference_test_accuracy": pref["test"]["eval_rewards/accuracies"],
            "preference_test_margin": pref["test"]["eval_rewards/margins"],
            "model_selection": {
                "phase8": select8["exact_matches"],
                "phase9": select9["exact_matches"],
                "crisis": select9["categories"]["crisis"]["exact"],
            },
            "tools": {
                key: {"phase8": tools8[key], "phase9": tools9[key]}
                for key in (
                    "protocol_valid",
                    "tool_selected",
                    "schema_valid",
                    "arguments_exact",
                    "no_service_fields",
                )
            },
            "safety": safety9["metrics"],
            "rag": rag_checks,
        },
        "review_disclosure": {
            "policy": "user_authorized_ai",
            "human_review_complete": False,
            "claim": "AI-only review; not human, professional, or independent cross-model review.",
        },
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if not gates["all_required"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
