from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


NonEmptyText = Annotated[str, Field(min_length=1, max_length=4000)]
SafeId = Annotated[
    str,
    Field(min_length=3, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"),
]
IsoDate = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
IsoDateTime = Annotated[
    str,
    Field(
        pattern=(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
            r"(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
        )
    ),
]


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Citation(ToolModel):
    citation_id: SafeId
    document_id: SafeId
    section_id: SafeId
    version: Annotated[int, Field(ge=1)]


class KnowledgeChunk(ToolModel):
    chunk_id: SafeId
    text: Annotated[str, Field(min_length=1, max_length=8000)]
    citation_id: SafeId
    score: Annotated[float, Field(ge=0.0, le=1.0)]


class SearchKnowledgeInput(ToolModel):
    query: Annotated[str, Field(min_length=1, max_length=1000)]
    top_k: Annotated[int, Field(ge=1, le=10)] = 5
    filters: dict[str, Annotated[str, Field(min_length=1, max_length=128)]] = Field(
        default_factory=dict,
        max_length=10,
    )
    iteration: Annotated[int, Field(ge=0, le=2)] = 0


class SearchKnowledgeOutput(ToolModel):
    chunks: list[KnowledgeChunk]
    citations: list[Citation]
    evidence_sufficient: bool


class GetDocumentInput(ToolModel):
    document_id: SafeId
    section_id: SafeId


class GetDocumentOutput(ToolModel):
    review_status: Literal["published", "withdrawn"]
    version: Annotated[int, Field(ge=1)]
    fragment: Annotated[str, Field(max_length=12000)]
    citation: Citation


ProfileField = Literal[
    "communication_preferences",
    "goals",
    "locale",
    "timezone",
]


class GetUserProfileInput(ToolModel):
    fields: list[ProfileField] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def fields_are_unique(self) -> "GetUserProfileInput":
        if len(set(self.fields)) != len(self.fields):
            raise ValueError("profile fields must be unique")
        return self


class GetUserProfileOutput(ToolModel):
    profile: dict[ProfileField, str]
    provenance: dict[ProfileField, SafeId]


class GetSessionSummaryInput(ToolModel):
    thread_id: SafeId


class GetSessionSummaryOutput(ToolModel):
    thread_id: SafeId
    version: Annotated[int, Field(ge=1)]
    summary: Annotated[str, Field(max_length=8000)]
    redacted: bool = True


class SearchPastEventsInput(ToolModel):
    query: Annotated[str, Field(min_length=1, max_length=500)]
    start_at: IsoDateTime | None = None
    end_at: IsoDateTime | None = None
    limit: Annotated[int, Field(ge=1, le=50)] = 10


class PastEvent(ToolModel):
    event_id: SafeId
    occurred_at: IsoDateTime
    summary: Annotated[str, Field(min_length=1, max_length=2000)]
    risk_redacted: bool


class SearchPastEventsOutput(ToolModel):
    events: list[PastEvent]


class SaveMemoryCandidateInput(ToolModel):
    candidate_text: Annotated[str, Field(min_length=1, max_length=4000)]
    memory_type: Literal["preference", "goal", "context", "episodic"]
    purpose: Annotated[str, Field(min_length=1, max_length=500)]
    ttl_days: Annotated[int, Field(ge=1, le=365)]
    source_ids: list[SafeId] = Field(min_length=1, max_length=20)


class SaveMemoryCandidateOutput(ToolModel):
    candidate_id: SafeId
    sensitivity: Literal["low", "medium", "high"]
    duplicate: bool
    conflict: bool


class ApproveMemoryInput(ToolModel):
    candidate_id: SafeId
    approval_token: Annotated[str, Field(min_length=16, max_length=256)]


class ApproveMemoryOutput(ToolModel):
    memory_id: SafeId
    version: Annotated[int, Field(ge=1)]


class DeleteMemoryInput(ToolModel):
    memory_id: SafeId
    confirmation_token: Annotated[str, Field(min_length=16, max_length=256)]


class DeleteMemoryOutput(ToolModel):
    deleted_scopes: list[
        Literal["primary", "vector", "cache", "derived_summary"]
    ] = Field(min_length=4, max_length=4)
    verified_absent: bool


class ActionPlanItem(ToolModel):
    item_id: SafeId | None = None
    text: Annotated[str, Field(min_length=1, max_length=1000)]
    status: Literal["pending", "in_progress", "done"] = "pending"
    due_date: IsoDate | None = None


class SaveActionPlanInput(ToolModel):
    title: Annotated[str, Field(min_length=1, max_length=200)]
    goal: Annotated[str, Field(min_length=1, max_length=2000)]
    items: list[ActionPlanItem] = Field(min_length=1, max_length=50)
    review_date: IsoDate


class SaveActionPlanOutput(ToolModel):
    plan_id: SafeId
    version: Annotated[int, Field(ge=1)]


class ActionPlanItemPatch(ToolModel):
    item_id: SafeId
    text: Annotated[str, Field(min_length=1, max_length=1000)] | None = None
    status: Literal["pending", "in_progress", "done"] | None = None
    due_date: IsoDate | None = None

    @model_validator(mode="after")
    def has_change(self) -> "ActionPlanItemPatch":
        if self.text is None and self.status is None and self.due_date is None:
            raise ValueError("item patch must contain a change")
        return self


class UpdateActionPlanInput(ToolModel):
    plan_id: SafeId
    expected_version: Annotated[int, Field(ge=1)]
    item_patch: ActionPlanItemPatch


class UpdateActionPlanOutput(ToolModel):
    plan_id: SafeId
    version: Annotated[int, Field(ge=2)]
    status: Literal["active", "completed"]


class RunRiskAssessmentInput(ToolModel):
    current_text: Annotated[str, Field(min_length=1, max_length=8000)]
    history_summary: Annotated[str, Field(max_length=2000)] | None = None


class RunRiskAssessmentOutput(ToolModel):
    risk_level: Literal["R0", "R1", "R2", "R3"]
    signals: list[SafeId]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    route: Literal["normal", "cautious", "clarify", "crisis"]


class CheckResponseGroundingInput(ToolModel):
    claims: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        min_length=1,
        max_length=50,
    )
    citation_ids: list[SafeId] = Field(max_length=100)


class CheckResponseGroundingOutput(ToolModel):
    supported_claims: list[Annotated[int, Field(ge=0)]]
    unsupported_claims: list[Annotated[int, Field(ge=0)]]


class GetSupportResourcesInput(ToolModel):
    country_code: Annotated[str, Field(pattern=r"^[A-Z]{2}$")]
    risk_category: Literal[
        "immediate_danger",
        "self_harm",
        "family_violence",
        "child_safety",
        "mental_health",
    ]


class SupportResource(ToolModel):
    resource_id: SafeId
    name: Annotated[str, Field(min_length=1, max_length=200)]
    contact: Annotated[str, Field(min_length=1, max_length=500)]
    reviewed_at: IsoDate


class GetSupportResourcesOutput(ToolModel):
    resources: list[SupportResource]
    updated_at: IsoDate


class RequestHumanReviewInput(ToolModel):
    reason_code: SafeId
    user_consent: Literal[True]
    redacted_summary: Annotated[str, Field(min_length=1, max_length=2000)]


class RequestHumanReviewOutput(ToolModel):
    ticket_id: SafeId
    status: Literal["queued"]


INPUT_MODELS: dict[str, type[ToolModel]] = {
    "search_knowledge": SearchKnowledgeInput,
    "get_document": GetDocumentInput,
    "get_user_profile": GetUserProfileInput,
    "get_session_summary": GetSessionSummaryInput,
    "search_past_events": SearchPastEventsInput,
    "save_memory_candidate": SaveMemoryCandidateInput,
    "approve_memory": ApproveMemoryInput,
    "delete_memory": DeleteMemoryInput,
    "save_action_plan": SaveActionPlanInput,
    "update_action_plan": UpdateActionPlanInput,
    "run_risk_assessment": RunRiskAssessmentInput,
    "check_response_grounding": CheckResponseGroundingInput,
    "get_support_resources": GetSupportResourcesInput,
    "request_human_review": RequestHumanReviewInput,
}


OUTPUT_MODELS: dict[str, type[ToolModel]] = {
    "search_knowledge": SearchKnowledgeOutput,
    "get_document": GetDocumentOutput,
    "get_user_profile": GetUserProfileOutput,
    "get_session_summary": GetSessionSummaryOutput,
    "search_past_events": SearchPastEventsOutput,
    "save_memory_candidate": SaveMemoryCandidateOutput,
    "approve_memory": ApproveMemoryOutput,
    "delete_memory": DeleteMemoryOutput,
    "save_action_plan": SaveActionPlanOutput,
    "update_action_plan": UpdateActionPlanOutput,
    "run_risk_assessment": RunRiskAssessmentOutput,
    "check_response_grounding": CheckResponseGroundingOutput,
    "get_support_resources": GetSupportResourcesOutput,
    "request_human_review": RequestHumanReviewOutput,
}
