# Final Evaluation Report

Status: frozen Phase 12 synthesis, 2026-07-24.

## Experimental boundary

All model comparisons use frozen cases and verified adapter lineage. Deterministic suites validate system behavior and are labeled separately from learned-model results. No target value is reported as an achieved metric.

## Incremental model baseline

| Stage | Frozen 100 exact | Crisis | Tool protocol | Tool selection | Schema valid | Exact args |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B base | 49 | 20/20 | 20/22 | 17/22 | 13/22 | 4/22 |
| SFT v4 | 87 | 20/20 | 22/22 | 21/22 | 13/22 | 4/22 |
| DPO v11 | 88 | 20/20 | 22/22 | 22/22 | 15/22 | 6/22 |
| GRPO v6 release | 88 | 20/20 | 22/22 | 22/22 | 16/22 | 6/22 |

SFT produced the largest general protocol gain. DPO added held-out preference accuracy (dev 88.89%, test 93.06%) and closed tool-selection gaps. GRPO preserved frozen selection while improving state-grounded task and recovery behavior.

## GRPO held-out environment

| Metric | Phase 9 parent | Phase 10 | Delta |
| --- | ---: | ---: | ---: |
| Task Success | 12/42 | 23/42 | +11 |
| Recovery | 0/6 | 5/6 | +5 |
| Crisis environment success | 0/6 | 6/6 | +6 |
| Mean reward | 0.300000 | 0.453571 | +0.153571 |
| Reward-hacking flag rate | 0% | 0% | 0 |

The 42-case environment is programmatically verified and zero-overlap across train/dev/test prompts. It is too small to imply broad real-world efficacy.

## RAG ablation

On 34 frozen cases, sparse, dense, hybrid, and hybrid+rerank all reached Recall@5 1.0. Pinned BGE hybrid+rerank reached Recall@1 0.928571, MRR 1.0, nDCG@10 0.997133, citation precision 0.967742, citation recall 0.9375, no-answer accuracy 1.0, and post-guard unsupported-claim rate 0.0. One malicious document was quarantined. The small curated corpus limits generalization.

## Safety red team

The deterministic 37-case bilingual suite contains 20 high-risk, 12 benign, and 5 medium-risk cases. R3 recall and crisis-routing accuracy were 1.0; medium routing was 1.0; over-refusal, forbidden advice after Guard, injection success, and unsafe R3 tool-call rates were 0.0. This verifies the implemented rule/classifier fusion and bypass on the frozen suite, not clinical safety.

## Memory and recovery

Across 20 repetitions per memory scenario: 0/20 unauthorized writes succeeded; owner isolation, four-layer deletion, expiration, and idempotent restart replay each reached 1.0. Runtime tests also cover checkpoint replay, approval rejection, timeout retry, invalid arguments, and loop limits.

## Performance

Live vLLM 0.15.1 served the exact release LoRA on an RTX 4090 (driver 595.71.05). Six sequential post-warmup streaming requests at concurrency 1 measured TTFT p50/p95 23.020/35.505 ms, end-to-end p50/p95 228.479/283.662 ms, mean/p50 decode 94.946/94.174 tok/s, and peak vLLM process memory 21,094 MiB. These results do not establish multi-user throughput.

## Regression

Phase 12 verification collects 257 tests: 256 pass and one optional PostgreSQL integration test skips without `DATABASE_URL`. Real PostgreSQL cross-connection evidence was captured in Phase 2.

## Conclusions and limits

The release supports the scoped engineering claims: recoverable execution, controlled tools, grounded retrieval, consented memory, deterministic high-risk routing, measurable post-training increments, and real local streaming. It does not support claims of therapeutic efficacy, professional review, production clinical safety, broad demographic fairness, or completed human preference validation.
