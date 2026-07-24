# Project Evolution

This repository unifies two predecessor projects into a safety-constrained tool-Agent research system.

| Stage | Frozen revision | Contribution retained | Limitation addressed here |
| --- | --- | --- | --- |
| `Metaware-counseling-Agent` | `1fd9ccc71775c98bb3025641c87bd1825e45f56b` | API contracts, deterministic risk routing, local RAG, trace and offline evaluation patterns | Fixed pipeline, lexical-only retrieval, and keyword-only risk logic |
| `Mini-LLM-PostTraining-Lab` | `40a818194ed76da473ab257671ccf7fa73b1ed8c` | Chat templates, SFT/DPO/GRPO scripts, serving and tool-loop experiments | Toy data, weak lineage, zero-reward GRPO, missing adapters, and rule-client metric inflation |
| Current Phase 0–12 | `0f2c103bc4c263193086d5426159cbe81ad28782` | Recoverable Agent runtime, policy tools, RAG, memory, safety, SFT/DPO/GRPO, serving, and release evidence | Exploratory single-run evidence and adaptive release-gate use |
| Confirmatory v1 | PENDING | Independent treatment stages, multi-seed ablation, sealed evaluation and statistical analysis | No results claimed until runs complete |

NanoGPT and foundation-model pretraining are intentionally excluded. Historical failures—including all-zero reward, missing parent adapters, protocol-breaking `<think>` output, DPO regressions, and repair-stage confounding—are retained as design evidence rather than rewritten as successes.
