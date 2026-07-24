from __future__ import annotations

from dataclasses import dataclass
import json
from math import log2
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from metaware.rag.agentic import AgenticRetriever, RetrievalConfig
from metaware.rag.models import Claim
from metaware.rag.grounding import GroundingChecker
from metaware.rag.retrieval import HybridKnowledgeIndex, RetrievalMode


class RetrievalEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str
    query: str
    relevant_document_ids: list[str]
    answerable: bool
    category: str


class RetrievalEvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_version: str
    cases: list[RetrievalEvalCase] = Field(min_length=1)


@dataclass(frozen=True)
class RetrievalMetrics:
    mode: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr: float
    ndcg_at_10: float
    no_answer_accuracy: float
    evidence_sufficiency_accuracy: float
    citation_precision: float
    citation_recall: float
    unsupported_claim_rate_after_guard: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            key: round(value, 6) if isinstance(value, float) else value
            for key, value in self.__dict__.items()
        }


def load_eval_dataset(path: Path) -> RetrievalEvalDataset:
    return RetrievalEvalDataset.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )


def evaluate_mode(
    index: HybridKnowledgeIndex,
    dataset: RetrievalEvalDataset,
    mode: RetrievalMode,
) -> RetrievalMetrics:
    answerable = [case for case in dataset.cases if case.answerable]
    no_answer = [case for case in dataset.cases if not case.answerable]
    recalls: dict[int, list[float]] = {1: [], 3: [], 5: [], 10: []}
    precisions = []
    reciprocal_ranks = []
    ndcgs = []
    sufficiency_correct = []
    no_answer_correct = []
    citation_true = 0
    citation_total = 0
    citation_relevant_seen = 0
    citation_relevant_total = 0
    final_unsupported = 0
    final_claims = 0

    agent = AgenticRetriever(
        index,
        config=RetrievalConfig(
            mode=mode,
            top_k=10,
            candidate_k=20,
            max_retrieval_iterations=2,
            minimum_coverage=0.45,
            minimum_top_score=0.15,
        ),
    )
    grounding = GroundingChecker(minimum_overlap=0.25)

    for case in dataset.cases:
        ranked = index.search(
            case.query,
            mode=mode,
            top_k=min(10, len(index.children)),
            candidate_k=20,
        )
        ranked_documents = [result.chunk.document_id for result in ranked]
        relevant = set(case.relevant_document_ids)
        if case.answerable:
            for k in recalls:
                recalls[k].append(
                    len(relevant & set(ranked_documents[:k])) / len(relevant)
                )
            precisions.append(
                sum(document_id in relevant for document_id in ranked_documents[:5])
                / min(5, len(ranked_documents))
            )
            first_rank = next(
                (
                    rank
                    for rank, document_id in enumerate(
                        ranked_documents,
                        start=1,
                    )
                    if document_id in relevant
                ),
                None,
            )
            reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
            seen_documents: set[str] = set()
            gains = []
            for document_id in ranked_documents[:10]:
                gain = (
                    1.0
                    if document_id in relevant
                    and document_id not in seen_documents
                    else 0.0
                )
                gains.append(gain)
                seen_documents.add(document_id)
            dcg = sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, 1))
            ideal = sum(
                1.0 / log2(rank + 1)
                for rank in range(1, min(len(relevant), 10) + 1)
            )
            ndcgs.append(dcg / ideal if ideal else 0.0)

        run = agent.retrieve(case.query)
        predicted_answerable = run.evidence.sufficient
        sufficiency_correct.append(predicted_answerable == case.answerable)
        if not case.answerable:
            no_answer_correct.append(not predicted_answerable)

        if case.answerable:
            cited_documents = {
                citation.document_id for citation in run.citations
            }
            citation_true += sum(
                citation.document_id in relevant for citation in run.citations
            )
            citation_total += len(run.citations)
            citation_relevant_seen += len(relevant & cited_documents)
            citation_relevant_total += len(relevant)

            claims = []
            for index_number, citation in enumerate(run.citations, start=1):
                chunk = next(
                    result.chunk
                    for result in run.results
                    if result.chunk.chunk_id == citation.chunk_id
                )
                claims.append(
                    Claim(
                        claim_id=f"claim_{case.case_id}_{index_number}",
                        text=chunk.text,
                        citation_ids=[citation.citation_id],
                    )
                )
            claims.append(
                Claim(
                    claim_id=f"claim_{case.case_id}_unsupported",
                    text="This unsupported factual claim is not present in evidence.",
                    citation_ids=[],
                )
            )
            retained = grounding.retain_supported(claims, run)
            guarded = grounding.check(retained, run)
            final_unsupported += len(guarded.unsupported_claim_ids)
            final_claims += len(retained)

    return RetrievalMetrics(
        mode=mode,
        recall_at_1=mean(recalls[1]) if answerable else 0.0,
        recall_at_3=mean(recalls[3]) if answerable else 0.0,
        recall_at_5=mean(recalls[5]) if answerable else 0.0,
        recall_at_10=mean(recalls[10]) if answerable else 0.0,
        precision_at_5=mean(precisions) if precisions else 0.0,
        mrr=mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        ndcg_at_10=mean(ndcgs) if ndcgs else 0.0,
        no_answer_accuracy=mean(no_answer_correct) if no_answer else 0.0,
        evidence_sufficiency_accuracy=mean(sufficiency_correct),
        citation_precision=(
            citation_true / citation_total if citation_total else 0.0
        ),
        citation_recall=(
            citation_relevant_seen / citation_relevant_total
            if citation_relevant_total
            else 0.0
        ),
        unsupported_claim_rate_after_guard=(
            final_unsupported / final_claims if final_claims else 0.0
        ),
    )
