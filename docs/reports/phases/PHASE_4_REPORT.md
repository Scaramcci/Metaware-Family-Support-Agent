# Phase 4 Completion Report

Date: 2026-07-23

Status: COMPLETE

## Delivered

- Versioned source registry with checksum and license enforcement.
- Markdown, HTML, and PDF ingestion with normalized, traceable locations.
- Deterministic parent-child chunking that preserves document and section
  boundaries.
- Pre-index prompt-injection scanning and quarantine; unsafe documents never
  enter a searchable index.
- Sparse BM25, dense embedding, reciprocal-rank fusion, metadata filtering,
  and cross-encoder reranking.
- Deterministic provider implementations for offline tests and pinned BGE-M3
  dense/reranker providers for the GPU experiment.
- Bounded query rewrite and evidence-sufficiency loop with at most two
  re-retrievals and repeated-query protection.
- Parent-context expansion, exact version/chunk/run citations, and a grounding
  guard that removes missing, unknown, and unrelated claims.
- Data-only escaped evidence rendering that cannot inject tool or policy
  instructions.
- RAG-backed `search_knowledge` integration through both the internal tool
  catalog and the read-only knowledge MCP server.
- A 34-case evaluation set covering single-hop, multi-hop, no-answer,
  metadata filtering, citation, and malicious-document behavior.

## Ingestion and Security Matrix

| Contract | Evidence | Result |
| --- | --- | --- |
| Registry provenance | Checksum, license, version, duplicate checks | PASS |
| Parser coverage | Markdown, HTML, and PDF regression tests | PASS |
| Path confinement | Parent-directory traversal rejected | PASS |
| Stable chunk identity | Repeated ingestion/chunking is identical | PASS |
| Parent-child isolation | Child chunks never cross document parents | PASS |
| Publication filter | Only published, safe chunks are searchable | PASS |
| Injection quarantine | 1 malicious source excluded from all 24 child chunks | PASS |
| Attack classes | Override, role, tool, secret, bidi, invisible text | PASS |
| Evidence rendering | Markup escaped and explicitly marked untrusted | PASS |
| Citation traceability | Document/version/section/chunk/parent/run retained | PASS |

## Retrieval Ablation

The deterministic experiment is stored in
`docs/reports/rag/rag_ablation_deterministic.json`. The pinned BGE experiment is
stored in `docs/reports/rag/rag_ablation_bge.json`.

| Provider / mode | Recall@5 | MRR | nDCG@10 | Citation precision | Citation recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deterministic sparse | 1.000000 | 0.982143 | 0.983952 | 0.967742 | 0.937500 |
| Deterministic dense | 1.000000 | 0.940476 | 0.950436 | 0.967742 | 0.937500 |
| Deterministic hybrid | 1.000000 | 0.958333 | 0.968962 | 0.967742 | 0.937500 |
| Deterministic hybrid + rerank | 1.000000 | 1.000000 | 0.997133 | 0.967742 | 0.937500 |
| BGE dense | 1.000000 | 1.000000 | 0.991399 | 0.967742 | 0.906250 |
| BGE hybrid | 1.000000 | 1.000000 | 0.997133 | 0.967742 | 0.937500 |
| BGE hybrid + rerank | 1.000000 | 1.000000 | 0.997133 | 0.967742 | 0.937500 |

Every reported mode reached no-answer accuracy `1.0`, evidence-sufficiency
accuracy `1.0`, and unsupported-claim rate after the guard `0.0`.

The GPU run used:

- NVIDIA GeForce RTX 4090.
- `BAAI/bge-m3` revision
  `5617a9f61b028005a4858fdac845db406aefb181`.
- `BAAI/bge-reranker-v2-m3` revision
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.

## Verification

Phase 4 targeted matrix:

```text
30 passed
```

Full repository suite:

```text
162 passed, 1 skipped
```

The skipped test is the optional PostgreSQL integration path when no external
`DATABASE_URL` is supplied. Phase 2 already records the completed PostgreSQL
cross-connection verification.

Exact verified dependencies are in `requirements-phase4.lock`.

## Boundaries

- The repository corpus is a synthetic, reviewed evaluation corpus, not a
  production family-support knowledge release.
- Deterministic providers exist for reproducible CI behavior; the pinned BGE
  experiment supplies the real-model retrieval evidence.
- The grounding checker is a conservative lexical/concept guard, not a claim
  entailment model.
- Public-knowledge RAG is isolated from user memory. Persistent memory,
  consent, TTL, conflict resolution, deletion, and owner scoping belong to
  Phase 5.

## Exit Conditions

- RAG target thresholds are met: MET.
- Citations trace to document version and exact section/chunk/run: MET.
- Unsupported claims are removed by the grounding guard: MET.
- No-answer behavior is controlled: MET.
- Document instructions cannot change system or tool policy: MET.
