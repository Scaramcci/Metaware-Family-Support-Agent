from __future__ import annotations

from hashlib import sha256
from typing import Protocol, Sequence

import numpy as np

from metaware.rag.text import concept_terms, tokenize


class DenseEncoder(Protocol):
    @property
    def version(self) -> str: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class PairReranker(Protocol):
    @property
    def version(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


class HashingDenseEncoder:
    """Deterministic offline encoder for contract tests and failure fallback."""

    def __init__(self, dimension: int = 512) -> None:
        if dimension < 32:
            raise ValueError("dimension must be at least 32")
        self.dimension = dimension

    @property
    def version(self) -> str:
        return f"hashing-canonical-v1-{self.dimension}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] & 1 else -1.0
                matrix[row, index] += sign
            norm = np.linalg.norm(matrix[row])
            if norm:
                matrix[row] /= norm
        return matrix


class TokenOverlapReranker:
    @property
    def version(self) -> str:
        return "token-overlap-reranker-v1"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        query_concepts = concept_terms(query)
        query_terms = {term for term in tokenize(query) if len(term) > 1}
        scores = []
        for passage in passages:
            passage_concepts = concept_terms(passage)
            passage_terms = {
                term for term in tokenize(passage) if len(term) > 1
            }
            concept_score = len(query_concepts & passage_concepts) / max(
                1, len(query_concepts)
            )
            lexical_score = len(query_terms & passage_terms) / max(
                1, len(query_terms)
            )
            scores.append(0.7 * concept_score + 0.3 * lexical_score)
        return np.asarray(scores, dtype=np.float32)


class SentenceTransformerDenseEncoder:
    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        cache_folder: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_name,
            revision=revision,
            cache_folder=cache_folder,
            device=device,
            trust_remote_code=False,
        )

    @property
    def version(self) -> str:
        return f"{self.model_name}@{self.revision or 'default'}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


class SentenceTransformerCrossEncoder:
    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        cache_folder: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.revision = revision
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_name,
            revision=revision,
            cache_folder=cache_folder,
            device=device,
            max_length=max_length,
            trust_remote_code=False,
            activation_fn=torch.nn.Sigmoid(),
        )

    @property
    def version(self) -> str:
        return f"{self.model_name}@{self.revision or 'default'}"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.empty((0,), dtype=np.float32)
        pairs = [(query, passage) for passage in passages]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(scores, dtype=np.float32).reshape(-1)
