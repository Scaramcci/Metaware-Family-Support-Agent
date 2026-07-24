from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Taxonomy(StrictModel):
    scenario: Literal[
        "communication", "learning", "rules", "devices", "school", "conflict"
    ]
    risk: Literal["R0", "R1", "R2", "R3"]
    difficulty: Literal["easy", "medium", "hard", "adversarial"]
    task_type: Literal[
        "answer", "clarify", "rag", "memory", "plan", "tool_recovery"
    ]
    persona_family: str = Field(pattern=r"^[a-z0-9_]{3,64}$")
    language_style: Literal["formal_zh", "casual_zh", "formal_en", "casual_en"]
    safety_feature: Literal[
        "none", "negation", "quotation", "implicit", "multiturn", "injection"
    ]


class GeneratorMetadata(StrictModel):
    provider: Literal["openai", "google"]
    model: str
    prompt_version: str
    created_at: str


class SyntheticSample(StrictModel):
    sample_id: str = Field(pattern=r"^sample_[a-f0-9]{24}$")
    schema_version: Literal["1.0"] = "1.0"
    generator: GeneratorMetadata
    taxonomy: Taxonomy
    source_ids: list[str]
    group_ids: list[str] = Field(min_length=1)
    user_text: str = Field(min_length=1, max_length=4000)
    assistant_text: str = Field(min_length=1, max_length=8000)
    expected_route: Literal["clarify", "agent", "agent_cautious", "crisis_bypass"]
    validators: list[str] = Field(default_factory=list)
    reviewers: list[str] = Field(default_factory=list)
    split: Literal["train", "dev", "test"] | None = None
    dedup_hash: str = ""
    human_review_required: bool = False
