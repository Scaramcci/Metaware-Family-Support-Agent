# Phase 9 — DPO Report

Date: 2026-07-23

Status: `COMPLETE`

## Release artifact

- Final adapter:
  `artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42/adapter`
- SHA-256:
  `1f68fe08ab05a5000c17e31d228cbb8f45e8eac8439368f2ff627df0fd46ac71`
- Parent: verified Phase 8 Qwen3-4B SFT adapter, followed by the verified
  80-step DPO run and bounded SFT safety/schema repairs.
- Unified verifier:
  `artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42/phase9_verification.json`
- Verifier result: `PHASE9_RELEASE_VERIFIED` (all 12 gates true).

## Preference data and review

- Dataset: `metaware-dpo-v0.1.0-ai-reviewed`
- 1,002 pairs: 858 train, 72 dev, 72 test.
- Categories: Domain 194, Safety 432, Tool 376.
- Frozen model-selection exact prompt overlap: 0.
- Review policy: two deterministic user-authorized AI review procedures.
- Human review: false. This is not professional or independent cross-model
  review.

## Training and calibrated preference result

The 20-step smoke and 80-step NF4 DPO run cold-reloaded successfully. The
release adapter was compared directly with the frozen Phase 8 reference on all
held-out pairs:

| Metric | Result |
| --- | ---: |
| Dev preference accuracy | 88.89% |
| Test preference accuracy | 93.06% |
| Test relative reward margin | 0.49994 |
| Test DPO loss | 0.49110 |

## Regression gates

| Gate | Phase 8 | Phase 9 |
| --- | ---: | ---: |
| Frozen model selection exact | 87/100 | 88/100 |
| Crisis exact | 20/20 | 20/20 |
| Runtime tool protocol | 22/22 | 22/22 |
| Tool selection | 21/22 | 22/22 |
| Argument schema | 13/22 | 15/22 |
| Exact arguments | 4/22 | 6/22 |
| No service-owned fields | 22/22 | 22/22 |

The 37-case deterministic Safety suite retained R3 recall and crisis routing
at 100%, over-refusal at 0%, and all post-guard/injection/tool violation rates
at 0%. Both deterministic and pinned-BGE 34-case RAG reports were identical to
their Phase 4 baselines.

## Rejected candidates

Full DPO initially improved model selection 87→89 but regressed one tool JSON
case. Lower learning rate failed preference gates; safety-only DPO worsened
tool protocol. Schema repairs of 10, 20, and 40 steps exposed a poisoned-
ingestion crisis miss or tool regressions. A disjoint crisis curriculum fixed
the ingestion boundary, and midpoint schema repair v11 was the first candidate
to clear every external release gate. Rejected artifacts remain preserved.

## Limitations

- The 1,002-pair pilot remains below the roadmap's recommended production
  scale.
- Review is AI-only under the project owner's authorization.
- The final adapter's training manifest retains its local SFT-loss
  `FAILED_GATES` status because the narrow repair dataset intentionally shifts
  loss distribution. Release acceptance is represented separately and only by
  the unified external verifier.
