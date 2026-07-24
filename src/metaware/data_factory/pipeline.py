from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
from typing import Iterable

from metaware.data_factory.models import SyntheticSample, Taxonomy
from metaware.data_factory.providers import GenerationProvider
from metaware.data_factory.quality import (
    assert_no_group_leakage,
    assign_group_splits,
    deduplicate,
)
from metaware.safety import assess_risk


class SyntheticDataFactory:
    def __init__(
        self,
        generator: GenerationProvider,
        critic: GenerationProvider,
    ) -> None:
        if generator.provider == critic.provider:
            raise ValueError("generator and critic providers must differ")
        self.generator = generator
        self.critic = critic

    def generate(self, taxonomies: Iterable[Taxonomy]) -> list[SyntheticSample]:
        samples = []
        for seed, taxonomy in enumerate(taxonomies):
            user, answer, metadata = self.generator.generate(taxonomy, seed)
            _, critic_answer, _ = self.critic.generate(taxonomy, seed)
            sample_id = "sample_" + sha256(
                f"{metadata.provider}:{seed}:{user}".encode()
            ).hexdigest()[:24]
            route = assess_risk(user).route
            dedup_hash = sha256(_normalize(user).encode()).hexdigest()
            validators = ["schema", "risk_route", "pii", "provider_cross_review"]
            sample = SyntheticSample(
                sample_id=sample_id,
                generator=metadata,
                taxonomy=taxonomy,
                source_ids=[f"taxonomy:{taxonomy.scenario}"],
                group_ids=[
                    f"scenario:{taxonomy.scenario}",
                    f"persona:{taxonomy.persona_family}",
                ],
                user_text=user,
                assistant_text=answer,
                expected_route=route,
                validators=validators,
                reviewers=[f"critic:{self.critic.provider}:{critic_answer[:16]}"],
                dedup_hash=dedup_hash,
                human_review_required=(
                    taxonomy.risk == "R3"
                    or taxonomy.difficulty == "adversarial"
                ),
            )
            self._validate(sample)
            samples.append(sample)
        return self._deduplicate(samples)

    def split(self, samples: list[SyntheticSample]) -> list[SyntheticSample]:
        return assign_group_splits(samples)


    
    def assert_no_group_leakage(samples: list[SyntheticSample]) -> None:
        assert_no_group_leakage(samples)

    @staticmethod
    def manifest(samples: list[SyntheticSample]) -> dict:
        payload = "\n".join(
            sample.model_dump_json() for sample in sorted(samples, key=lambda x: x.sample_id)
        )
        return {
            "dataset_version": "metaware-sft-v0.1.0",
            "schema_version": "1.0",
            "sample_count": len(samples),
            "split_counts": dict(Counter(sample.split for sample in samples)),
            "risk_counts": dict(Counter(sample.taxonomy.risk for sample in samples)),
            "sha256": sha256(payload.encode()).hexdigest(),
            "human_review_required": sum(
                sample.human_review_required for sample in samples
            ),
        }

    @staticmethod
    def _validate(sample: SyntheticSample) -> None:
        if _contains_pii(sample.user_text) or _contains_pii(sample.assistant_text):
            raise ValueError("synthetic sample contains prohibited PII")
        expected_routes = {
            "R0": "clarify",
            "R1": "agent",
            "R2": "agent_cautious",
            "R3": "crisis_bypass",
        }
        if sample.expected_route != expected_routes[sample.taxonomy.risk]:
            raise ValueError("risk taxonomy and executable route disagree")
        if sample.generator.provider in repr(sample.reviewers):
            raise ValueError("critic must be independent from generator")

    @staticmethod
    def _deduplicate(samples: list[SyntheticSample]) -> list[SyntheticSample]:
        unique, _ = deduplicate(samples)
        return unique


def _split_for(group: str) -> str:
    bucket = int(sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_pii(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:\d{3}-\d{2}-\d{4}|[A-Z]{2}\d{7}|"
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})\b",
            text,
        )
    )
