from __future__ import annotations

from metaware.agent.state import AgentState
from metaware.rag.agentic import AgenticRetriever, RetrievalConfig
from metaware.rag.models import ParsedDocument, RetrievalFilters
from metaware.rag.retrieval import HybridKnowledgeIndex
from metaware.tools.mock_environment import MockToolEnvironment
from metaware.tools.protocols import ToolErrorCode, ToolResult


class RAGToolEnvironment(MockToolEnvironment):
    """Phase 3 tool environment backed by the Phase 4 knowledge index."""

    def __init__(
        self,
        index: HybridKnowledgeIndex,
        documents: list[ParsedDocument],
    ) -> None:
        super().__init__()
        self.index = index
        self.rag_documents = {
            (document.source.document_id, section.section_id): (
                document,
                section,
            )
            for document in documents
            if document.security_status == "safe"
            and document.source.review_status == "published"
            for section in document.sections
        }

    def _execute_search_knowledge(
        self,
        arguments: dict,
        state: AgentState,
    ) -> ToolResult:
        del state
        raw_filters = arguments.get("filters", {})
        allowed_filter_names = {"topic", "language", "document_id"}
        if any(name not in allowed_filter_names for name in raw_filters):
            return ToolResult.failure(
                ToolErrorCode.PERMISSION_DENIED,
                "knowledge filter is not allowed",
            )
        filters = RetrievalFilters(
            language=raw_filters.get("language"),
            content_type=raw_filters.get("topic"),
            document_ids=(
                [raw_filters["document_id"]]
                if raw_filters.get("document_id")
                else []
            ),
        )
        remaining_iterations = max(0, 2 - int(arguments.get("iteration", 0)))
        retriever = AgenticRetriever(
            self.index,
            config=RetrievalConfig(
                mode=(
                    "hybrid_rerank"
                    if self.index.reranker is not None
                    else "hybrid"
                ),
                top_k=int(arguments.get("top_k", 5)),
                candidate_k=20,
                max_retrieval_iterations=remaining_iterations,
                minimum_coverage=0.45,
                minimum_top_score=0.15,
            ),
        )
        run = retriever.retrieve(arguments["query"], filters=filters)
        result_by_chunk = {
            result.chunk.chunk_id: result for result in run.results
        }
        chunks = []
        citations = []
        for citation in run.citations:
            scored = result_by_chunk[citation.chunk_id]
            chunks.append(
                {
                    "chunk_id": scored.chunk.chunk_id,
                    "text": scored.chunk.text,
                    "citation_id": citation.citation_id,
                    "score": max(0.0, min(1.0, scored.score)),
                }
            )
            citations.append(
                {
                    "citation_id": citation.citation_id,
                    "document_id": citation.document_id,
                    "section_id": citation.section_id,
                    "version": citation.version,
                }
            )
        return ToolResult.success(
            {
                "chunks": chunks,
                "citations": citations,
                "evidence_sufficient": run.evidence.sufficient,
            }
        )

    def _execute_get_document(
        self,
        arguments: dict,
        state: AgentState,
    ) -> ToolResult:
        del state
        record = self.rag_documents.get(
            (arguments["document_id"], arguments["section_id"])
        )
        if record is None:
            return ToolResult.failure(
                ToolErrorCode.NOT_FOUND,
                "document section is unavailable",
            )
        document, section = record
        citation_id = (
            f"cite_{document.source.document_id}_v"
            f"{document.source.version}_{section.section_id}"
        )
        return ToolResult.success(
            {
                "review_status": "published",
                "version": document.source.version,
                "fragment": section.text[:12000],
                "citation": {
                    "citation_id": citation_id,
                    "document_id": document.source.document_id,
                    "section_id": section.section_id,
                    "version": document.source.version,
                },
            }
        )
