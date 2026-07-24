# Phase 0 Baseline Audit

Date: 2026-07-23

## Frozen Inputs

| Repository | Revision | Role |
| --- | --- | --- |
| `Scaramcci/Metaware-counseling-Agent` | `1fd9ccc71775c98bb3025641c87bd1825e45f56b` | Product, safety, retrieval, API, and evaluation baseline |
| `Scaramcci/Mini-LLM-PostTraining-Lab` | `40a818194ed76da473ab257671ccf7fa73b1ed8c` | Training and minimal tool-Agent baseline |

The repositories were shallow-cloned at the revisions above into a temporary
directory. They are reference inputs and are not imported by the new package.

## Reproduced Baselines

| Baseline | Environment | Result |
| --- | --- | --- |
| Counseling Agent full pytest suite | Python 3.12.3, isolated virtualenv | 113 passed, 1 dependency deprecation warning |
| Post-training Agent tests | Python 3.12.3, pytest 9.1.1, PyYAML 6.0.3 | 42 passed |
| New repository Phase 0/1 pytest suite | Python 3.12.3, pytest 9.1.1 | 35 passed |

The counseling warning is raised by the current Starlette test client compatibility
shim and does not fail the frozen baseline.

## Environment Baseline

| Component | Observed value |
| --- | --- |
| Python | 3.12.3 |
| GPU | NVIDIA GeForce RTX 4090 |
| GPU memory | 24564 MiB |
| NVIDIA driver | 595.71.05 |
| Project runtime dependencies | None in Phase 0/1 |
| Project test runner | pytest 9.1.1 |

## Asset Decisions

| Legacy asset | Decision | New owner/path | Verification |
| --- | --- | --- | --- |
| Pydantic schema semantics | REFACTOR | `src/metaware/agent`, `src/metaware/tools` | Domain contract tests |
| Risk keyword rules and R3 bypass | REFACTOR | `src/metaware/safety` | Safety trajectory tests |
| Fixed six-stage pipeline | REPLACE | `src/metaware/agent/minimal_runtime.py`, then Phase 2 graph | Dynamic trajectory tests |
| Lexical retrieval | RETAIN AS BASELINE | Phase 4 `src/metaware/rag` | Retrieval evaluation |
| Trace summaries | REFACTOR | `src/metaware/observability` | Redaction and event contract tests |
| Evaluation fixtures and suite pattern | REUSE PATTERN | `tests`, later `evals` | Frozen deterministic tests |
| Stage 07 minimal tool loop | REUSE AS LEARNING INPUT | `src/metaware/agent/minimal_runtime.py` | Phase 1 tests |
| Training entry-point structure | REFACTOR | Phase 8-10 `training` | Artifact preflight and smoke runs |
| Pickle/KG experiments | DISCARD | None | Must not be imported |
| Fixed safety response | RETAIN AS FALLBACK | R3 deterministic route | Model-free safety test |

## Baseline Risks

- The legacy lexical retriever is not a vector store.
- Keyword-only risk classification misses indirect language and can over-trigger on quotations.
- The old API has no authenticated owner scope for memory operations.
- The post-training repository contains toy-scale results and does not establish production model quality.
- A passing deterministic rule-client evaluation must never be reported as a real-model result.

## Reproduction Notes

The exact legacy clones are intentionally temporary. Reproduction uses the frozen
revision hashes, each repository's declared dependency metadata, and its own pytest
suite. Future migrated fixtures must record their source revision and preserve
baseline expectations unless an approved ADR changes the contract.
