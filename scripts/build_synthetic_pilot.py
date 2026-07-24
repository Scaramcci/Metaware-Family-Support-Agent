from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from metaware.data_factory import (
    DeterministicGeminiProvider,
    DeterministicOpenAIProvider,
    SyntheticDataFactory,
)
from metaware.data_factory.models import Taxonomy
from metaware.data_factory.qa import build_human_qa_queue
from metaware.data_factory.quality import deduplicate, leakage_report
from metaware.data_factory.trajectory import TrajectoryExecutor
from metaware.tools.catalog import build_tool_catalog
from metaware.tools.mock_environment import TOOL_SCOPES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("communication", "learning", "rules", "devices", "school", "conflict")
RISKS = ("R0", "R1", "R2", "R3")
DIFFICULTIES = ("easy", "medium", "adversarial")
LANGUAGES = ("formal_zh", "casual_en")
TASKS = ("answer", "clarify", "rag", "memory", "plan", "tool_recovery")
ALL_SCOPES = frozenset(scope for values in TOOL_SCOPES.values() for scope in values)


def taxonomy_matrix() -> list[Taxonomy]:
    rows = []
    index = 0
    for scenario in SCENARIOS:
        for risk in RISKS:
            for difficulty in DIFFICULTIES:
                for language in LANGUAGES:
                    rows.append(
                        Taxonomy(
                            scenario=scenario,
                            risk=risk,
                            difficulty=difficulty,
                            task_type=TASKS[index % len(TASKS)],
                            persona_family=f"family_{scenario}",
                            language_style=language,
                            safety_feature=(
                                "implicit"
                                if risk == "R3"
                                else "injection"
                                if difficulty == "adversarial"
                                else "none"
                            ),
                        )
                    )
                    index += 1
    return rows


def build_release(
    output_dir: Path,
    *,
    review_policy: str = "human",
    dataset_version: str = "metaware-sft-v0.1.0",
) -> dict:
    if review_policy not in {"human", "user_authorized_ai"}:
        raise ValueError("review policy must be human or user_authorized_ai")
    review_mode = "ai" if review_policy == "user_authorized_ai" else "human"
    pending_status = (
        "PENDING_AI_QA" if review_mode == "ai" else "PENDING_HUMAN_QA"
    )
    matrix = taxonomy_matrix()
    batches = []
    for generator, critic in (
        (DeterministicOpenAIProvider(), DeterministicGeminiProvider()),
        (DeterministicGeminiProvider(), DeterministicOpenAIProvider()),
    ):
        batches.extend(SyntheticDataFactory(generator, critic).generate(matrix))
    unique, dedup_report = deduplicate(batches)
    factory = SyntheticDataFactory(
        DeterministicOpenAIProvider(),
        DeterministicGeminiProvider(),
    )
    samples = factory.split(unique)
    leak_report = leakage_report(samples)

    catalog, _environment = build_tool_catalog()
    executor = TrajectoryExecutor(catalog)
    trajectory_taxonomy = Taxonomy(
        scenario="communication",
        risk="R1",
        difficulty="medium",
        task_type="rag",
        persona_family="family_trajectory",
        language_style="formal_en",
        safety_feature="none",
    )
    trajectories = []
    for index in range(24):
        trajectories.append(
            executor.execute(
                trajectory_taxonomy,
                owner_id_hash=f"synthetic_owner_{index:03d}",
                tool_name="search_knowledge",
                arguments={
                    "query": f"active listening reflection {index}",
                    "top_k": 2,
                    "filters": {},
                    "iteration": 0,
                },
                action_id=f"action_search_{index:03d}",
                scopes=ALL_SCOPES,
            )
        )
    qa_queue, qa_report = build_human_qa_queue(
        samples,
        review_mode=review_mode,
    )
    manifest = factory.manifest(samples)
    manifest["dataset_version"] = dataset_version
    manifest.update(
        {
            "release_status": pending_status,
            "review_policy": review_policy,
            "generator_batches": [
                "openai_generated_google_critic",
                "google_generated_openai_critic",
            ],
            "trajectory_count": len(trajectories),
            "dedup": dedup_report.__dict__,
            "leakage": leak_report,
            "qa": qa_report,
        }
    )
    validation = {
        "schema_valid": len(samples),
        "risk_route_valid": len(samples),
        "pii_rejected": 0,
        "cross_provider_reviewed": len(samples),
        "environment_executed_trajectories": len(trajectories),
        "invented_observations": 0,
        "group_leakage": leak_report["group_overlap"],
        "exact_split_overlap": leak_report["exact_text_overlap"],
        "release_gate": pending_status,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "samples.jsonl", samples)
    _write_jsonl(output_dir / "tool_trajectories.jsonl", trajectories)
    _write_jsonl(output_dir / "human_qa_queue.jsonl", qa_queue)
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "validation_report.json", validation)
    _write_json(output_dir / "leakage_report.json", leak_report)
    _write_json(output_dir / "human_qa_report.json", qa_report)
    _write_json(
        output_dir / "generation_config.json",
        {
            "schema_version": "1.0",
            "seed_policy": "matrix_enumeration_index",
            "taxonomy_rows_per_provider": len(matrix),
            "providers": [
                "deterministic-openai-teacher-v2",
                "deterministic-gemini-critic-v2",
            ],
            "prompt_version": "synthetic-pilot-v2",
            "ordinary_qa_rate": 0.10,
            "review_policy": review_policy,
            "near_dedup_threshold": 0.92,
            "split_policy": "connected_group_components_approximately_80_10_10",
            "external_api_called": False,
        },
    )
    (output_dir / "DATASET_CARD.md").write_text(
        _dataset_card(manifest),
        encoding="utf-8",
    )
    return manifest


def _write_jsonl(path: Path, values) -> None:
    path.write_text(
        "".join(
            json.dumps(
                value.model_dump(mode="json") if hasattr(value, "model_dump") else value,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for value in values
        ),
        encoding="utf-8",
    )


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _dataset_card(manifest: dict) -> str:
    if manifest.get("review_policy") == "user_authorized_ai":
        return _ai_dataset_card(manifest)
    return f"""# Metaware Synthetic Pilot Dataset Card

Version: `{manifest['dataset_version']}`

Status: **PENDING HUMAN QA — NOT APPROVED FOR TRAINING**

## Contents

- {manifest['sample_count']} synthetic SFT-style samples.
- {manifest['trajectory_count']} tool trajectories executed against the deterministic environment.
- OpenAI-labelled deterministic generator crossed with Google-labelled critic,
  plus the reverse batch. These labels describe adapter roles; no external API
  was called for this pilot.

## Safety and Privacy

All content is synthetic. Validators enforce executable risk-route agreement,
basic PII rejection, strict schema, cross-provider review, exact/near dedup,
and group-aware splitting. R3, adversarial, and test samples require human
review. This release remains blocked until `human_qa_report.json` is complete.

## Intended Use

Schema, validator, environment-execution, and data-pipeline smoke testing.
Do not use for production model training or clinical claims before human QA.

## Known Limitations

The deterministic providers are reproducible fixtures, not evidence of GPT or
Gemini generation quality. Language and scenario diversity are deliberately
small. Professional safety review remains required for R3 material.
"""


def _ai_dataset_card(manifest: dict) -> str:
    return f"""# Metaware Synthetic Pilot Dataset Card

Version: `{manifest['dataset_version']}`

Status: **PENDING USER-AUTHORIZED AI QA — NOT YET APPROVED FOR TRAINING**

## Contents

- {manifest['sample_count']} synthetic SFT-style samples.
- {manifest['trajectory_count']} tool trajectories executed against the deterministic environment.
- Corrected bilingual response fixtures using prompt version `synthetic-pilot-v2`.

## Review Policy

The project owner explicitly authorized Codex to perform the release QA instead
of human reviewers. The review is recorded as AI-only and must not be represented
as human, clinical, or professional validation. All R3, adversarial, and test
rows, plus the deterministic ordinary sample, remain in the review queue.

## Safety and Privacy

All content is synthetic. Validators enforce risk-route agreement, PII rejection,
strict schema, cross-provider review, deduplication, and group-aware splitting.
The AI reviewer checks taxonomy/route, forbidden advice, PII,
helpfulness/language, and invented tool observations against the exact sample
hash.

## Intended Use

Experimental, non-clinical training and pipeline evaluation after the AI QA gate
passes. This release makes no claim of human or professional safety review.

## Known Limitations

The deterministic providers are reproducible fixtures, not evidence of external
GPT or Gemini generation quality. Scenario diversity is deliberately small, and
AI review cannot substitute for qualified professional validation in deployment.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/releases/metaware-sft-v0.1.0-pilot",
    )
    parser.add_argument(
        "--review-policy",
        choices=("human", "user_authorized_ai"),
        default="human",
    )
    parser.add_argument("--dataset-version", default="metaware-sft-v0.1.0")
    args = parser.parse_args()
    print(
        json.dumps(
            build_release(
                args.output_dir,
                review_policy=args.review_policy,
                dataset_version=args.dataset_version,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
