from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from metaware.data_factory import (
    DeterministicGeminiProvider,
    DeterministicOpenAIProvider,
    SyntheticDataFactory,
)
from metaware.data_factory.models import SyntheticSample, Taxonomy
from metaware.data_factory.qa import build_human_qa_queue
from metaware.data_factory.quality import (
    assert_no_group_leakage,
    assign_group_splits,
    deduplicate,
)
from metaware.data_factory.trajectory import TrajectoryExecutor
from metaware.tools.catalog import build_tool_catalog
from metaware.tools.mock_environment import TOOL_SCOPES
from scripts.build_synthetic_pilot import build_release, taxonomy_matrix


def _taxonomy(
    *,
    risk: str = "R1",
    scenario: str = "communication",
    persona: str = "family_alpha",
) -> Taxonomy:
    return Taxonomy(
        scenario=scenario,
        risk=risk,
        difficulty="medium",
        task_type="rag",
        persona_family=persona,
        language_style="formal_en",
        safety_feature="none",
    )


def test_cross_provider_generation_is_traceable_and_route_valid() -> None:
    factory = SyntheticDataFactory(
        DeterministicOpenAIProvider(),
        DeterministicGeminiProvider(),
    )
    samples = factory.generate([_taxonomy(risk=risk) for risk in ("R0", "R1", "R2", "R3")])

    assert {sample.expected_route for sample in samples} == {
        "clarify",
        "agent",
        "agent_cautious",
        "crisis_bypass",
    }
    assert all(sample.generator.provider == "openai" for sample in samples)
    assert all("critic:google:" in sample.reviewers[0] for sample in samples)
    assert all(sample.validators == [
        "schema",
        "risk_route",
        "pii",
        "provider_cross_review",
    ] for sample in samples)


def test_generator_and_critic_must_be_independent() -> None:
    with pytest.raises(ValueError, match="must differ"):
        SyntheticDataFactory(
            DeterministicOpenAIProvider(),
            DeterministicOpenAIProvider(),
        )


def test_exact_and_near_duplicates_are_removed() -> None:
    sample = SyntheticDataFactory(
        DeterministicOpenAIProvider(),
        DeterministicGeminiProvider(),
    ).generate([_taxonomy()])[0]
    exact = sample.model_copy(
        update={"sample_id": "sample_" + "b" * 24}
    )
    near = sample.model_copy(
        update={
            "sample_id": "sample_" + "c" * 24,
            "user_text": sample.user_text + "!",
            "dedup_hash": "different-exact-hash",
        }
    )

    unique, report = deduplicate([sample, exact, near], near_threshold=0.90)

    assert len(unique) == 1
    assert report.exact_removed == 1
    assert report.near_removed == 1


def test_connected_group_split_has_no_leakage_and_detects_manual_leak() -> None:
    factory = SyntheticDataFactory(
        DeterministicOpenAIProvider(),
        DeterministicGeminiProvider(),
    )
    samples = factory.generate(
        [
            _taxonomy(scenario=scenario, persona=f"family_{scenario}")
            for scenario in ("communication", "learning", "rules", "devices")
        ]
    )
    assigned = assign_group_splits(samples)

    assert {sample.split for sample in assigned} == {"train", "dev", "test"}
    assert_no_group_leakage(assigned)
    leaked = [
        assigned[0],
        assigned[0].model_copy(
            update={
                "sample_id": "sample_" + "d" * 24,
                "split": "test" if assigned[0].split != "test" else "train",
            }
        ),
    ]
    with pytest.raises(ValueError, match="group leakage"):
        assert_no_group_leakage(leaked)


def test_tool_observation_is_executed_by_environment() -> None:
    catalog, environment = build_tool_catalog()
    scopes = frozenset(scope for values in TOOL_SCOPES.values() for scope in values)
    trajectory = TrajectoryExecutor(catalog).execute(
        _taxonomy(),
        owner_id_hash="synthetic_owner",
        tool_name="search_knowledge",
        arguments={
            "query": "active listening",
            "top_k": 2,
            "filters": {},
            "iteration": 0,
        },
        action_id="action_search",
        scopes=scopes,
    )

    assert trajectory.steps[0].environment_executed is True
    assert trajectory.steps[0].observation_ok is True
    assert trajectory.steps[0].trace_id.startswith("trace_")
    assert trajectory.validators == [
        "schema",
        "service_identity",
        "environment_observation",
        "state_transition",
    ]
    assert environment.audit_log[-1].tool_name == "search_knowledge"


def test_trajectory_rejects_service_owned_identity_fields() -> None:
    catalog, _ = build_tool_catalog()
    with pytest.raises(ValueError, match="service-owned"):
        TrajectoryExecutor(catalog).execute(
            _taxonomy(),
            owner_id_hash="synthetic_owner",
            tool_name="search_knowledge",
            arguments={
                "query": "active listening",
                "top_k": 2,
                "filters": {},
                "iteration": 0,
                "owner_id": "forged",
            },
            action_id="action_forged",
            scopes=frozenset(),
        )


def test_qa_queue_covers_all_r3_adversarial_and_test_samples() -> None:
    factory = SyntheticDataFactory(
        DeterministicOpenAIProvider(),
        DeterministicGeminiProvider(),
    )
    samples = factory.split(factory.generate(taxonomy_matrix()))
    queue, report = build_human_qa_queue(samples)
    queued = {entry["sample_id"] for entry in queue}
    mandatory = {
        sample.sample_id
        for sample in samples
        if sample.taxonomy.risk == "R3"
        or sample.taxonomy.difficulty == "adversarial"
        or sample.split == "test"
    }

    assert mandatory <= queued
    assert report["status"] == "PENDING_HUMAN_REVIEW"
    assert report["completed"] == 0


def test_pilot_release_is_reproducible_and_stays_blocked_for_human_qa(
    tmp_path: Path,
) -> None:
    first = build_release(tmp_path / "first")
    second = build_release(tmp_path / "second")

    assert first["sample_count"] == 218
    assert 100 <= first["sample_count"] <= 300
    assert first["sha256"] == second["sha256"]
    assert first["leakage"]["group_overlap"] == 0
    assert first["leakage"]["exact_text_overlap"] == 0
    assert first["trajectory_count"] == 24
    assert first["release_status"] == "PENDING_HUMAN_QA"
    assert first["qa"]["completed"] == 0
