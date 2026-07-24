from __future__ import annotations

from pathlib import PurePosixPath
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
GitCommit = Annotated[str, Field(pattern=r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$")]
Treatment = Literal["T0", "T1", "T2", "T3", "T4", "T5", "T6"]
RunStatus = Literal["PENDING", "RUNNING", "ACCEPTED", "REJECTED", "BLOCKED"]
DatasetRole = Literal["train", "dev", "release_gate", "sealed_test", "human_eval"]

EXPECTED_OPERATIONS = {
    "T0": "none",
    "T1": "prompt_only",
    "T2": "sft",
    "T3": "dpo",
    "T4": "sft_repair",
    "T5": "grpo",
    "T6": "recovery_safety_repair",
}
EXPECTED_PARENTS = {
    "T0": None,
    "T1": None,
    "T2": "T0",
    "T3": "T2",
    "T4": "T3",
    "T5": "T4",
    "T6": "T5",
}


class ResearchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class GitState(ResearchModel):
    commit_sha: GitCommit
    dirty: bool


class ModelIdentity(ResearchModel):
    model_id: str = Field(min_length=1, max_length=300)
    revision: str = Field(min_length=1, max_length=300)
    model_sha256: Sha256 | None = None
    tokenizer_sha256: Sha256
    chat_template_sha256: Sha256


class ParentArtifact(ResearchModel):
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,127}$")
    treatment: Treatment
    artifact_kind: Literal["base_model", "adapter"]
    artifact_sha256: Sha256


class DatasetReference(ResearchModel):
    dataset_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,127}$")
    version: str = Field(min_length=1, max_length=100)
    role: DatasetRole
    manifest_sha256: Sha256
    content_sha256: Sha256 | None = None
    path: str | None = Field(default=None, max_length=500)
    access: Literal["available", "withheld"]

    @model_validator(mode="after")
    def withheld_data_has_no_repository_path(self) -> "DatasetReference":
        if self.access == "withheld" and self.path is not None:
            raise ValueError("withheld data must not expose a repository path")
        if self.access == "available" and self.path is None:
            raise ValueError("available data requires a repository path")
        return self


class EnvironmentRecord(ResearchModel):
    python: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    packages_sha256: Sha256
    cuda: str | None = None
    driver: str | None = None
    gpu: str | None = None
    gpu_memory_mib: int | None = Field(default=None, gt=0)
    elapsed_seconds: float | None = Field(default=None, ge=0)
    gpu_hours: float | None = Field(default=None, ge=0)


class EvidenceFile(ResearchModel):
    path: str = Field(min_length=1, max_length=500)
    sha256: Sha256
    kind: Literal["raw_output", "metrics", "rollouts", "config", "log", "report"]

    @model_validator(mode="after")
    def path_is_relative(self) -> "EvidenceFile":
        value = PurePosixPath(self.path)
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("evidence paths must be repository-relative")
        return self


class ResearchRunManifest(ResearchModel):
    schema_version: Literal["1.0"]
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,127}$")
    created_at: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")]
    status: RunStatus
    purpose: Literal[
        "training",
        "development_evaluation",
        "release_evaluation",
        "sealed_evaluation",
    ]
    treatment: Treatment
    operation: Literal[
        "none",
        "prompt_only",
        "sft",
        "dpo",
        "sft_repair",
        "grpo",
        "recovery_safety_repair",
    ]
    git: GitState
    command: list[str] = Field(min_length=1)
    seed: int = Field(ge=0, le=2**32 - 1)
    model: ModelIdentity
    parent: ParentArtifact | None
    datasets: list[DatasetReference] = Field(min_length=1)
    environment: EnvironmentRecord
    outputs: list[EvidenceFile] = Field(default_factory=list)
    decision_reason: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def enforce_lineage_and_data_boundaries(self) -> "ResearchRunManifest":
        expected_operation = EXPECTED_OPERATIONS[self.treatment]
        if self.operation != expected_operation:
            raise ValueError(
                f"{self.treatment} must use operation {expected_operation}"
            )
        expected_parent = EXPECTED_PARENTS[self.treatment]
        if expected_parent is None and self.parent is not None:
            raise ValueError(f"{self.treatment} must not have an adapter parent")
        if expected_parent is not None:
            if self.parent is None or self.parent.treatment != expected_parent:
                raise ValueError(
                    f"{self.treatment} requires parent treatment {expected_parent}"
                )
            expected_kind = "base_model" if self.treatment == "T2" else "adapter"
            if self.parent.artifact_kind != expected_kind:
                raise ValueError(
                    f"{self.treatment} requires a {expected_kind} parent artifact"
                )
        sealed = [item for item in self.datasets if item.role == "sealed_test"]
        if self.purpose == "sealed_evaluation":
            if not sealed or any(item.access != "available" for item in sealed):
                raise ValueError(
                    "sealed evaluation requires an available sealed-test reference"
                )
        elif sealed:
            raise ValueError("sealed test is forbidden outside sealed evaluation")
        command_text = " ".join(self.command).lower()
        if self.purpose != "sealed_evaluation" and re.search(
            r"(?:^|[/_.-])sealed(?:[/_.-]|$)", command_text
        ):
            raise ValueError("command references sealed data outside final evaluation")
        if self.status == "ACCEPTED" and not self.outputs:
            raise ValueError("accepted runs require hashed output evidence")
        return self


class TreatmentSpec(ResearchModel):
    treatment: Treatment
    name: str = Field(min_length=1)
    parent: Treatment | None
    operation: str = Field(min_length=1)


class HypothesisSpec(ResearchModel):
    hypothesis_id: Literal["H1", "H2", "H3", "H4", "H5", "H6"]
    comparison: list[Treatment] = Field(min_length=2)
    primary_metrics: list[str] = Field(min_length=1)
    statistical_test: Literal[
        "exact_mcnemar",
        "multi_seed_bootstrap",
        "paired_difference",
    ]


class RewardAblationSpec(ResearchModel):
    reward_id: Literal["R0", "R1", "R2", "R3", "R4"]
    components: list[str] = Field(min_length=1)


class DataBoundarySpec(ResearchModel):
    role: DatasetRole
    mutable: bool
    permitted_uses: list[str] = Field(min_length=1)


class StatisticsPlan(ResearchModel):
    alpha: float = Field(gt=0, lt=1)
    confidence_level: float = Field(gt=0, lt=1)
    proportion_interval: Literal["wilson"]
    paired_test: Literal["exact_mcnemar"]
    multi_seed_summary: Literal["mean_sd_bootstrap_ci"]
    multiplicity_correction: Literal["holm"]
    bootstrap_resamples: int = Field(ge=1000)


class SealedTestPolicy(ResearchModel):
    custody: Literal["user_held"]
    repository_content_status: Literal["absent"]
    manifest_status: Literal["PENDING"]
    maximum_confirmatory_runs: Literal[1]
    invalidation_requires_new_version: Literal[True]


class HumanEvaluationPolicy(ResearchModel):
    release_gate: Literal["non_blocking"]
    current_status: Literal["PENDING"]
    minimum_samples: int = Field(ge=60)
    minimum_reviewers: int = Field(ge=2)
    claims_require_completion: Literal[True]


class ConfirmatoryProtocol(ResearchModel):
    schema_version: Literal["1.0"]
    protocol_id: str = Field(pattern=r"^confirmatory_v\d+$")
    project_version: Literal["0.2.0"]
    baseline_commit: GitCommit
    study_status: Literal["PREREGISTERED"]
    exploratory_boundary: str = Field(min_length=1)
    tier_a_model: str = Field(min_length=1)
    tier_b_model: str = Field(min_length=1)
    tier_a_seeds: list[int] = Field(min_length=3)
    tier_b_seeds: list[int] = Field(min_length=1)
    treatments: list[TreatmentSpec]
    hypotheses: list[HypothesisSpec]
    reward_ablations: list[RewardAblationSpec]
    data_boundaries: list[DataBoundarySpec]
    statistics: StatisticsPlan
    sealed_test: SealedTestPolicy
    human_evaluation: HumanEvaluationPolicy

    @model_validator(mode="after")
    def protocol_is_complete(self) -> "ConfirmatoryProtocol":
        if len(set(self.tier_a_seeds)) != len(self.tier_a_seeds):
            raise ValueError("Tier A seeds must be unique")
        treatments = {item.treatment: item for item in self.treatments}
        if (
            len(self.treatments) != len(EXPECTED_OPERATIONS)
            or set(treatments) != set(EXPECTED_OPERATIONS)
        ):
            raise ValueError("protocol must define T0 through T6 exactly once")
        for treatment, expected_operation in EXPECTED_OPERATIONS.items():
            item = treatments[treatment]
            if item.operation != expected_operation:
                raise ValueError(f"{treatment} operation does not match lineage")
            if item.parent != EXPECTED_PARENTS[treatment]:
                raise ValueError(f"{treatment} parent does not match lineage")
        hypotheses = {item.hypothesis_id: item for item in self.hypotheses}
        expected_comparisons = {
            "H1": ["T0", "T1", "T2"],
            "H2": ["T2", "T3"],
            "H3": ["T3", "T4"],
            "H4": ["T4", "T5"],
            "H5": ["T4", "T5"],
            "H6": ["T0", "T1", "T2", "T3", "T4", "T5", "T6"],
        }
        if len(self.hypotheses) != 6 or set(hypotheses) != set(expected_comparisons):
            raise ValueError("protocol must define H1 through H6 exactly once")
        if any(
            hypotheses[key].comparison != comparison
            for key, comparison in expected_comparisons.items()
        ):
            raise ValueError("hypothesis comparisons do not match preregistered lineage")
        rewards = {item.reward_id: item for item in self.reward_ablations}
        if len(self.reward_ablations) != 5 or set(rewards) != {
            "R0", "R1", "R2", "R3", "R4"
        }:
            raise ValueError("protocol must define R0 through R4 exactly once")
        for current, previous in (("R1", "R0"), ("R2", "R1"), ("R3", "R2"), ("R4", "R3")):
            if not set(rewards[previous].components).issubset(rewards[current].components):
                raise ValueError("reward ablations must add components cumulatively")
        boundaries = {item.role: item for item in self.data_boundaries}
        if len(self.data_boundaries) != 5 or set(boundaries) != {
            "train", "dev", "release_gate", "sealed_test", "human_eval"
        }:
            raise ValueError("protocol must define all five data boundaries")
        if not boundaries["train"].mutable or any(
            boundaries[role].mutable
            for role in ("dev", "release_gate", "sealed_test", "human_eval")
        ):
            raise ValueError("only the training boundary may be mutable")
        return self


class FrozenTestSummary(ResearchModel):
    collected: int = Field(ge=0)
    passed: int = Field(ge=0)
    skipped: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_reconcile(self) -> "FrozenTestSummary":
        if self.passed + self.skipped != self.collected:
            raise ValueError("frozen test counts do not reconcile")
        return self


class ExploratoryBaselineSnapshot(ResearchModel):
    schema_version: Literal["1.0"]
    snapshot_id: Literal["phase12_exploratory_baseline"]
    status: Literal["FROZEN"]
    source_commit: GitCommit
    phase_range: Literal["0-12"]
    evidence_classification: Literal["exploratory_engineering_study"]
    legacy_revisions: dict[str, GitCommit]
    tests: FrozenTestSummary
    evidence_paths: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def legacy_sources_are_complete(self) -> "ExploratoryBaselineSnapshot":
        if set(self.legacy_revisions) != {
            "Metaware-counseling-Agent",
            "Mini-LLM-PostTraining-Lab",
        }:
            raise ValueError("both frozen legacy revisions are required")
        return self


class ArtifactEntry(ResearchModel):
    artifact_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,127}$")
    stage: Treatment | Literal["exploratory_phase12"]
    repository_path: str = Field(min_length=1, max_length=500)
    status: Literal["local_only", "published", "pending"]
    location: str | None = Field(default=None, max_length=2000)
    license: str = Field(min_length=1, max_length=200)
    size_bytes: int | None = Field(default=None, ge=0)
    sha256: Sha256 | None = None
    parent_sha256: Sha256 | None = None

    @model_validator(mode="after")
    def published_artifact_is_fetchable(self) -> "ArtifactEntry":
        path = PurePosixPath(self.repository_path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("artifact repository path must be relative")
        if self.status == "published" and (
            self.location is None or self.size_bytes is None or self.sha256 is None
        ):
            raise ValueError("published artifacts require location, size, and hash")
        if self.status == "local_only" and (
            self.size_bytes is None or self.sha256 is None
        ):
            raise ValueError("local-only artifacts require size and hash")
        return self


class ArtifactIndex(ResearchModel):
    schema_version: Literal["1.0"]
    artifacts: list[ArtifactEntry]

    @model_validator(mode="after")
    def entries_are_unique(self) -> "ArtifactIndex":
        identifiers = [item.artifact_id for item in self.artifacts]
        paths = [item.repository_path for item in self.artifacts]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("artifact IDs must be unique")
        if len(paths) != len(set(paths)):
            raise ValueError("artifact repository paths must be unique")
        return self
