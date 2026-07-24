from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from metaware.rag.models import (
    Citation,
    EvidenceDecision,
    RetrievalFilters,
    RetrievalIteration,
    RetrievalRun,
    ScoredChunk,
)
from metaware.rag.retrieval import HybridKnowledgeIndex, RetrievalMode
from metaware.rag.text import (
    CANONICAL_TERMS,
    canonical_concepts,
    concept_terms,
)


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = 5
    candidate_k: int = 20
    max_retrieval_iterations: int = 2
    minimum_coverage: float = 0.6
    minimum_top_score: float = 0.2


class EvidenceSufficiency:
    def __init__(
        self,
        *,
        minimum_coverage: float = 0.6,
        minimum_top_score: float = 0.2,
    ) -> None:
        self.minimum_coverage = minimum_coverage
        self.minimum_top_score = minimum_top_score

    def evaluate(
        self,
        query: str,
        results: list[ScoredChunk],
    ) -> EvidenceDecision:
        if not results:
            return EvidenceDecision(
                sufficient=False,
                coverage=0.0,
                reason_code="no_results",
            )
        query_concepts = concept_terms(query)
        evidence_concepts = set().union(
            *(concept_terms(result.chunk.text) for result in results)
        )
        if not query_concepts:
            coverage = 1.0
            missing: list[str] = []
        else:
            covered = query_concepts & evidence_concepts
            coverage = len(covered) / len(query_concepts)
            missing = sorted(query_concepts - evidence_concepts)
        if results[0].score < self.minimum_top_score:
            return EvidenceDecision(
                sufficient=False,
                coverage=coverage,
                reason_code="low_relevance",
                missing_concepts=missing,
            )
        if coverage < self.minimum_coverage:
            return EvidenceDecision(
                sufficient=False,
                coverage=coverage,
                reason_code="missing_concepts",
                missing_concepts=missing,
            )
        return EvidenceDecision(
            sufficient=True,
            coverage=coverage,
            reason_code="sufficient",
        )


class QueryRewriter:
    def rewrite(
        self,
        query: str,
        *,
        missing_concepts: list[str],
        iteration: int,
    ) -> str:
        additions: list[str] = []
        lowered = query.lower()
        for alias, canonical in CANONICAL_TERMS.items():
            if alias in lowered and canonical not in lowered:
                additions.append(canonical)
        additions.extend(missing_concepts[:4])
        additions = list(dict.fromkeys(additions))
        if not additions:
            additions = (
                ["family communication practical guidance"]
                if iteration == 1
                else ["parent child support steps"]
            )
        rewritten = f"{query} {' '.join(additions)}".strip()
        if rewritten == query:
            rewritten = f"{query} retrieval_iteration_{iteration}"
        return rewritten


class AgenticRetriever:
    def __init__(
        self,
        index: HybridKnowledgeIndex,
        *,
        config: RetrievalConfig | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        if not 0 <= self.config.max_retrieval_iterations <= 2:
            raise ValueError("retrieval iteration budget must be between 0 and 2")
        self.rewriter = rewriter or QueryRewriter()
        self.sufficiency = EvidenceSufficiency(
            minimum_coverage=self.config.minimum_coverage,
            minimum_top_score=self.config.minimum_top_score,
        )

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalRun:
        original_query = query.strip()
        if not original_query:
            raise ValueError("query must not be empty")
        run_digest = sha256(
            (
                f"{self.index.index_version}|{self.config.mode}|"
                f"{original_query}|{filters.model_dump_json() if filters else ''}"
            ).encode("utf-8")
        ).hexdigest()[:20]
        run_id = f"retrieval_{run_digest}"
        current_query = original_query
        seen_queries: set[str] = set()
        iterations: list[RetrievalIteration] = []
        accumulated: dict[str, ScoredChunk] = {}
        decision = EvidenceDecision(
            sufficient=False,
            coverage=0.0,
            reason_code="no_results",
        )

        for iteration in range(self.config.max_retrieval_iterations + 1):
            if current_query in seen_queries:
                break
            seen_queries.add(current_query)
            current_results = self.index.search(
                current_query,
                mode=self.config.mode,
                top_k=self.config.top_k,
                candidate_k=self.config.candidate_k,
                filters=filters,
            )
            for result in current_results:
                previous = accumulated.get(result.chunk.chunk_id)
                if previous is None or result.score > previous.score:
                    accumulated[result.chunk.chunk_id] = result
            merged = _rank_accumulated(accumulated, self.config.top_k)
            decision = self.sufficiency.evaluate(original_query, merged)
            iterations.append(
                RetrievalIteration(
                    iteration=iteration,
                    query=current_query,
                    mode=self.config.mode,
                    result_chunk_ids=[
                        result.chunk.chunk_id for result in current_results
                    ],
                    evidence=decision,
                )
            )
            if decision.sufficient or iteration == self.config.max_retrieval_iterations:
                break
            rewritten = self.rewriter.rewrite(
                current_query,
                missing_concepts=decision.missing_concepts,
                iteration=iteration + 1,
            )
            if rewritten in seen_queries:
                break
            current_query = rewritten

        results = _rank_accumulated(accumulated, self.config.top_k)
        evidence_results = _select_evidence_results(
            original_query,
            results,
            decision,
            maximum=3,
        )
        parent_ids = list(
            dict.fromkeys(
                result.chunk.parent_id for result in evidence_results
            )
        )
        parents = [
            self.index.parents[parent_id]
            for parent_id in parent_ids
            if parent_id in self.index.parents
        ]
        citations = [
            _citation_for(result, run_id) for result in evidence_results
        ]
        return RetrievalRun(
            retrieval_run_id=run_id,
            original_query=original_query,
            final_query=current_query,
            mode=self.config.mode,
            index_version=self.index.index_version,
            encoder_version=self.index.encoder_version,
            reranker_version=self.index.reranker_version,
            iterations=iterations,
            results=results,
            parent_contexts=parents,
            citations=citations,
            evidence=decision,
        )


def _rank_accumulated(
    accumulated: dict[str, ScoredChunk],
    top_k: int,
) -> list[ScoredChunk]:
    ranked = sorted(
        accumulated.values(),
        key=lambda result: (-result.score, result.chunk.chunk_id),
    )[:top_k]
    return [
        result.model_copy(update={"rank": rank})
        for rank, result in enumerate(ranked, start=1)
    ]


def _select_evidence_results(
    query: str,
    results: list[ScoredChunk],
    decision: EvidenceDecision,
    *,
    maximum: int,
) -> list[ScoredChunk]:
    if not decision.sufficient:
        return []
    remaining = set(concept_terms(query))
    target_count = min(2, max(1, len(canonical_concepts(query))))
    selection_limit = min(maximum, target_count)
    selected: list[ScoredChunk] = []
    candidates = list(results)
    while candidates and len(selected) < selection_limit:
        best = max(
            candidates,
            key=lambda result: (
                len(remaining & concept_terms(result.chunk.text)),
                result.score,
                -result.rank,
            ),
        )
        contribution = remaining & concept_terms(best.chunk.text)
        if remaining and not contribution:
            break
        selected.append(best)
        remaining -= contribution
        candidates.remove(best)
        if not remaining:
            break
    return selected


def _citation_for(result: ScoredChunk, run_id: str) -> Citation:
    chunk = result.chunk
    digest = sha256(f"{run_id}:{chunk.chunk_id}".encode("utf-8")).hexdigest()[:20]
    return Citation(
        citation_id=f"cite_{digest}",
        document_id=chunk.document_id,
        version=chunk.version,
        chunk_id=chunk.chunk_id,
        parent_id=chunk.parent_id,
        section_id=chunk.section_id,
        title=chunk.title,
        publisher=chunk.publisher,
        source_url=chunk.source_url,
        location=chunk.location,
        retrieval_run_id=run_id,
    )
