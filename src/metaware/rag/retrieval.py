from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from metaware.rag.models import (
    ChildChunk,
    ChunkSet,
    RetrievalFilters,
    ScoredChunk,
)
from metaware.rag.providers import DenseEncoder, PairReranker
from metaware.rag.text import tokenize


RetrievalMode = Literal["sparse", "dense", "hybrid", "hybrid_rerank"]


class HybridKnowledgeIndex:
    def __init__(
        self,
        chunks: ChunkSet,
        *,
        dense_encoder: DenseEncoder,
        reranker: PairReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        if not chunks.children:
            raise ValueError("knowledge index requires at least one child chunk")
        self.chunk_set = chunks
        self.children = list(chunks.children)
        self.parents = {parent.parent_id: parent for parent in chunks.parents}
        self.dense_encoder = dense_encoder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self._bm25 = BM25Okapi([tokenize(chunk.text) for chunk in self.children])
        self._dense_matrix = dense_encoder.encode(
            [self._embedding_text(chunk) for chunk in self.children]
        )
        if self._dense_matrix.shape[0] != len(self.children):
            raise ValueError("dense encoder returned the wrong row count")

    @property
    def index_version(self) -> str:
        return self.chunk_set.index_version

    @property
    def encoder_version(self) -> str:
        return self.dense_encoder.version

    @property
    def reranker_version(self) -> str | None:
        return self.reranker.version if self.reranker else None

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 20,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        if not query.strip():
            return []
        if not 1 <= top_k <= 50:
            raise ValueError("top_k must be between 1 and 50")
        candidate_k = max(top_k, min(candidate_k, len(self.children)))
        allowed = self._allowed_indexes(filters or RetrievalFilters())
        if not allowed:
            return []

        sparse_raw = np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
        query_vector = self.dense_encoder.encode([query])[0]
        dense_raw = np.asarray(self._dense_matrix @ query_vector, dtype=np.float32)
        sparse_scores = _min_max(sparse_raw, allowed)
        dense_scores = np.clip((dense_raw + 1.0) / 2.0, 0.0, 1.0)

        sparse_rank = _rank_indexes(sparse_scores, allowed)
        dense_rank = _rank_indexes(dense_scores, allowed)
        if mode == "sparse":
            candidate_indexes = sparse_rank[:candidate_k]
            base_scores = sparse_scores
        elif mode == "dense":
            candidate_indexes = dense_rank[:candidate_k]
            base_scores = dense_scores
        else:
            fused = np.zeros(len(self.children), dtype=np.float32)
            for rank, index in enumerate(sparse_rank, start=1):
                fused[index] += 1.0 / (self.rrf_k + rank)
            for rank, index in enumerate(dense_rank, start=1):
                fused[index] += 1.0 / (self.rrf_k + rank)
            candidate_indexes = _rank_indexes(fused, allowed)[:candidate_k]
            base_scores = _min_max(fused, allowed)

        rerank_scores: dict[int, float] = {}
        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise ValueError("hybrid_rerank requires a reranker")
            scores = self.reranker.score(
                query,
                [self.children[index].text for index in candidate_indexes],
            )
            rerank_scores = {
                index: float(scores[position])
                for position, index in enumerate(candidate_indexes)
            }
            candidate_indexes.sort(
                key=lambda index: (
                    -rerank_scores[index],
                    -float(base_scores[index]),
                    self.children[index].chunk_id,
                )
            )

        results = []
        for rank, index in enumerate(candidate_indexes[:top_k], start=1):
            fusion_score = (
                float(base_scores[index])
                if mode in {"hybrid", "hybrid_rerank"}
                else None
            )
            rerank_score = rerank_scores.get(index)
            final_score = rerank_score if rerank_score is not None else float(
                base_scores[index]
            )
            results.append(
                ScoredChunk(
                    chunk=self.children[index],
                    score=final_score,
                    sparse_score=float(sparse_scores[index]),
                    dense_score=float(dense_scores[index]),
                    fusion_score=fusion_score,
                    rerank_score=rerank_score,
                    rank=rank,
                )
            )
        return results

    def _allowed_indexes(self, filters: RetrievalFilters) -> list[int]:
        document_ids = set(filters.document_ids)
        return [
            index
            for index, chunk in enumerate(self.children)
            if chunk.review_status == "published"
            and chunk.security_status == "safe"
            and (filters.language is None or chunk.language == filters.language)
            and (filters.region is None or chunk.region == filters.region)
            and (
                filters.content_type is None
                or chunk.content_type == filters.content_type
            )
            and (not document_ids or chunk.document_id in document_ids)
        ]

    @staticmethod
    def _embedding_text(chunk: ChildChunk) -> str:
        heading = " > ".join(chunk.heading_path)
        return f"{chunk.title}\n{heading}\n{chunk.text}"


def _rank_indexes(scores: np.ndarray, allowed: Sequence[int]) -> list[int]:
    return sorted(
        allowed,
        key=lambda index: (-float(scores[index]), index),
    )


def _min_max(scores: np.ndarray, allowed: Sequence[int]) -> np.ndarray:
    normalized = np.zeros_like(scores, dtype=np.float32)
    if not allowed:
        return normalized
    selected = scores[list(allowed)]
    minimum = float(selected.min())
    maximum = float(selected.max())
    if maximum - minimum < 1e-12:
        if maximum > 0:
            normalized[list(allowed)] = 1.0
        return normalized
    normalized[list(allowed)] = (selected - minimum) / (maximum - minimum)
    return normalized
