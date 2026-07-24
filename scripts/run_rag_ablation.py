from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

from metaware.rag.evaluation import evaluate_mode, load_eval_dataset
from metaware.rag.ingestion import IngestionPipeline, ParentChildChunker
from metaware.rag.providers import (
    HashingDenseEncoder,
    SentenceTransformerCrossEncoder,
    SentenceTransformerDenseEncoder,
    TokenOverlapReranker,
)
from metaware.rag.retrieval import HybridKnowledgeIndex


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BGE_DENSE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["deterministic", "bge"],
        default="deterministic",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs/reports/rag/rag_ablation.json",
    )
    parser.add_argument(
        "--cache-folder",
        type=Path,
        default=PROJECT_ROOT / ".cache/huggingface",
    )
    args = parser.parse_args()

    pipeline = IngestionPipeline(PROJECT_ROOT / "data/rag/sources")
    registry = pipeline.load_registry(PROJECT_ROOT / "data/rag/source_registry.json")
    documents = pipeline.ingest_registry(registry)
    chunks = ParentChildChunker().chunk(documents)

    if args.provider == "bge":
        encoder = SentenceTransformerDenseEncoder(
            "BAAI/bge-m3",
            revision=BGE_DENSE_REVISION,
            cache_folder=str(args.cache_folder),
            device="cuda",
            batch_size=16,
        )
        reranker = SentenceTransformerCrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            revision=BGE_RERANKER_REVISION,
            cache_folder=str(args.cache_folder),
            device="cuda",
            batch_size=16,
        )
    else:
        encoder = HashingDenseEncoder()
        reranker = TokenOverlapReranker()

    started = monotonic()
    index = HybridKnowledgeIndex(
        chunks,
        dense_encoder=encoder,
        reranker=reranker,
    )
    dataset = load_eval_dataset(PROJECT_ROOT / "evals/rag/cases.json")
    metrics = [
        evaluate_mode(index, dataset, mode).to_dict()
        for mode in ("sparse", "dense", "hybrid", "hybrid_rerank")
    ]
    payload = {
        "dataset_version": dataset.dataset_version,
        "source_registry_version": registry.registry_version,
        "index_version": chunks.index_version,
        "provider": args.provider,
        "encoder_version": encoder.version,
        "reranker_version": reranker.version,
        "document_count": len(documents),
        "quarantined_document_count": sum(
            document.security_status == "quarantined" for document in documents
        ),
        "parent_chunk_count": len(chunks.parents),
        "child_chunk_count": len(chunks.children),
        "case_count": len(dataset.cases),
        "elapsed_seconds": round(monotonic() - started, 4),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
