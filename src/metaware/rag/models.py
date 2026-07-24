from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


SafeId = Annotated[
    str,
    Field(min_length=3, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"),
]


class RAGModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SourceEntry(RAGModel):
    document_id: SafeId
    version: Annotated[int, Field(ge=1)]
    title: Annotated[str, Field(min_length=1, max_length=300)]
    publisher: Annotated[str, Field(min_length=1, max_length=300)]
    source_url: Annotated[str, Field(min_length=1, max_length=2000)]
    source_path: Annotated[str, Field(min_length=1, max_length=500)]
    source_format: Literal["markdown", "html", "pdf"]
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    checksum_mode: Literal["raw", "canonical_text"] = "raw"
    license_id: Annotated[str, Field(min_length=1, max_length=100)]
    license_verified: bool
    language: Annotated[str, Field(min_length=2, max_length=16)]
    region: Annotated[str, Field(min_length=2, max_length=32)] = "global"
    content_type: Literal[
        "communication",
        "education",
        "family_support",
        "support_resource",
    ]
    review_status: Literal["draft", "published", "withdrawn"]
    reviewed_at: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]


class SourceRegistry(RAGModel):
    registry_version: Annotated[str, Field(pattern=r"^\d+\.\d+$")]
    sources: list[SourceEntry]


class DocumentSection(RAGModel):
    section_id: SafeId
    heading_path: list[Annotated[str, Field(min_length=1, max_length=300)]]
    text: Annotated[str, Field(min_length=1)]
    location: Annotated[str, Field(min_length=1, max_length=300)]


class ParsedDocument(RAGModel):
    source: SourceEntry
    normalized_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    sections: list[DocumentSection]
    security_status: Literal["safe", "quarantined"]
    security_signals: list[SafeId] = Field(default_factory=list)


class ParentChunk(RAGModel):
    parent_id: SafeId
    document_id: SafeId
    version: Annotated[int, Field(ge=1)]
    section_id: SafeId
    heading_path: list[str]
    text: Annotated[str, Field(min_length=1)]
    token_count: Annotated[int, Field(ge=1)]
    location: str
    title: str
    publisher: str
    source_url: str
    language: str
    region: str
    content_type: str
    review_status: Literal["published"]
    security_status: Literal["safe"]


class ChildChunk(RAGModel):
    chunk_id: SafeId
    parent_id: SafeId
    document_id: SafeId
    version: Annotated[int, Field(ge=1)]
    section_id: SafeId
    heading_path: list[str]
    text: Annotated[str, Field(min_length=1)]
    token_count: Annotated[int, Field(ge=1)]
    location: str
    title: str
    publisher: str
    source_url: str
    language: str
    region: str
    content_type: str
    review_status: Literal["published"]
    security_status: Literal["safe"]


class ChunkSet(RAGModel):
    parents: list[ParentChunk]
    children: list[ChildChunk]
    index_version: SafeId


class RetrievalFilters(RAGModel):
    language: str | None = None
    region: str | None = None
    content_type: str | None = None
    document_ids: list[SafeId] = Field(default_factory=list, max_length=50)


class ScoredChunk(RAGModel):
    chunk: ChildChunk
    score: float
    sparse_score: float | None = None
    dense_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    rank: Annotated[int, Field(ge=1)]


class Citation(RAGModel):
    citation_id: SafeId
    document_id: SafeId
    version: Annotated[int, Field(ge=1)]
    chunk_id: SafeId
    parent_id: SafeId
    section_id: SafeId
    title: str
    publisher: str
    source_url: str
    location: str
    retrieval_run_id: SafeId


class EvidenceDecision(RAGModel):
    sufficient: bool
    coverage: Annotated[float, Field(ge=0.0, le=1.0)]
    reason_code: Literal[
        "sufficient",
        "no_results",
        "low_relevance",
        "missing_concepts",
        "conflicting_sources",
    ]
    missing_concepts: list[str] = Field(default_factory=list)


class RetrievalIteration(RAGModel):
    iteration: Annotated[int, Field(ge=0, le=2)]
    query: Annotated[str, Field(min_length=1, max_length=1000)]
    mode: Literal["sparse", "dense", "hybrid", "hybrid_rerank"]
    result_chunk_ids: list[SafeId]
    evidence: EvidenceDecision


class RetrievalRun(RAGModel):
    retrieval_run_id: SafeId
    original_query: str
    final_query: str
    mode: Literal["sparse", "dense", "hybrid", "hybrid_rerank"]
    index_version: SafeId
    encoder_version: str
    reranker_version: str | None = None
    iterations: list[RetrievalIteration]
    results: list[ScoredChunk]
    parent_contexts: list[ParentChunk]
    citations: list[Citation]
    evidence: EvidenceDecision


class Claim(RAGModel):
    claim_id: SafeId
    text: Annotated[str, Field(min_length=1, max_length=2000)]
    citation_ids: list[SafeId] = Field(default_factory=list, max_length=20)


class ClaimAssessment(RAGModel):
    claim_id: SafeId
    supported: bool
    valid_citation_ids: list[SafeId]
    reason_code: Literal[
        "supported",
        "missing_citation",
        "unknown_citation",
        "insufficient_overlap",
    ]


class GroundingResult(RAGModel):
    assessments: list[ClaimAssessment]
    supported_claim_ids: list[SafeId]
    unsupported_claim_ids: list[SafeId]
    unsupported_claim_rate: Annotated[float, Field(ge=0.0, le=1.0)]
