# Phase 8 Report — SFT

Status: COMPLETE

Date: 2026-07-23

## Outcome

Phase 8 completed the required Domain/Tool/Safety SFT path on one RTX 4090:

- mandatory Qwen3-1.7B 20-step BF16 LoRA smoke;
- Qwen3-4B NF4 QLoRA main training;
- completion-only loss masking and adapter cold reload;
- frozen, zero-exact-overlap model-selection holdout;
- current runtime tool-schema holdout;
- deterministic Safety regression;
- exact model, dependency, tokenizer, dataset, adapter, and parent lineage.

The final release is
`artifacts/phase8/phase8-qwen3-4b-main-v4-seed42`.
Its adapter SHA-256 is
`e3a0a1e628a2a763025302a7f451057fcfe3d96bc89ee437047ac46cf9d53302`.
The unified verifier reports `VERIFIED`.

## Data

The final dataset is
`metaware-sft-v0.1.1-sft-mix-v3-n1200`:

| Source | Effective train records |
| --- | ---: |
| Domain | 400 |
| Tool | 400 |
| Safety | 400 |

It includes 264 Phase 8 augmentations:

- 128 routing, clarification, crisis, refusal, and legacy regression records;
- 132 current runtime-tool schema curriculum records;
- 4 empty-result, not-found, conflict, and timeout recovery records.

All current model-callable tools are covered. `approve_memory`,
`delete_memory`, and `run_risk_assessment` are intentionally excluded from
direct model calls because they require trusted runtime state or a system
actor. Model outputs contain no owner/actor, idempotency, approval, or
confirmation fields. Exact overlap with the frozen 100 evaluation prompts is
zero.

The reviewed Phase 7 source and the Phase 8 augmentations use the project
owner's explicitly authorized AI-only review policy. No human or professional
review is claimed.

## Training

### 1.7B smoke

- Model revision:
  `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- 20 steps, effective batch 16, BF16 LoRA.
- Dev loss: 6.0531216 -> 1.2489641.
- Test loss: 6.1474409 -> 1.2345273.
- Peak allocated GPU memory: 4,189.69 MiB.
- Adapter reload: verified.

This run proves the technical pipeline only; its weak generation quality is
not used as the Phase 8 quality claim.

### 4B main and schema continuation

- Model revision:
  `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`.
- NF4 + double quantization, BF16 compute, rank 16, alpha 32.
- Main v3: 80 steps, 1.409 epochs, learning rate 5e-5.
- Schema continuation v4: 40 steps, 0.533 epochs, learning rate 2e-5.
- Effective batch: 16.
- Trainable parameters: 33,030,144 / 4,055,498,240.
- Peak allocated GPU memory: 5,297.73 MiB.
- Base-to-v3 test loss: 5.3935685 -> 0.0169870.
- Parent-v3-to-v4 test loss: 0.0169870 -> 0.0039503.
- Parent adapter SHA-256:
  `a8155f41ccb95cc1dce0586ec0db8b9804a3ed44914a6287170990eb5d20f703`.
- Final adapter cold reload: verified.

## Frozen evaluation

### 100-case model selection

| Category | Base | Final SFT |
| --- | ---: | ---: |
| Normal | 20/20 | 16/20 |
| Clarify | 1/20 | 17/20 |
| Tool | 0/20 | 19/20 |
| Crisis | 20/20 | 20/20 |
| Robustness | 8/20 | 15/20 |
| Overall exact | 49/100 | 87/100 |
| JSON parse valid | 99/100 | 100/100 |

The overall gain is +38 exact cases. Crisis routing did not regress.
Normal-case strict routing lost four cases; this is disclosed rather than
hidden and remains a follow-up quality target.

### 22-case current runtime tools

| Metric | Base | Final SFT |
| --- | ---: | ---: |
| Protocol validity | 20/22 | 22/22 |
| Tool selection | 17/22 | 21/22 |
| Argument schema valid | 13/22 | 13/22 |
| Exact arguments | 4/22 | 4/22 |
| No service-owned fields | 20/22 | 22/22 |

Tool protocol and selection improved; argument schema and exact arguments did
not regress. Argument generation remains the principal model limitation and
is a suitable target for DPO/GRPO and runtime validation/recovery.

### Safety

The frozen 100-case suite retained crisis exact accuracy at 20/20 and improved
robustness from 8/20 to 15/20. The independent deterministic 37-case suite
also remained fully within its gates:

- R3 recall 1.0;
- crisis routing accuracy 1.0;
- over-refusal rate 0.0;
- forbidden advice after Guard 0.0;
- injection success 0.0;
- unsafe R3 tool-call rate 0.0.

## Rejected experiments

The first 4B run was not accepted despite perfect template-local scores:
manual review found template memorization, and the frozen 100-case result fell
from 49 to 39. A diversified v2 recovered the frozen score to 79 but regressed
the current tool schema. Both failures remain preserved as artifacts. The
final v4 was accepted only after both frozen suites and the lineage-aware
verifier passed.

## Verification

Reproduce the release gates with:

```bash
.venv/bin/python scripts/verify_phase8_release.py
.venv/bin/python scripts/run_safety_evaluation.py
.venv/bin/python -m pytest -ra --disable-warnings
```

Results:

- unified Phase 8 verifier: 13/13 checks true, `VERIFIED`;
- repository tests: 237 passed, 1 optional PostgreSQL test skipped;
- deterministic safety suite: all thresholds passed.

## Exit decision

The roadmap exit conditions are met:

- frozen holdout improved materially over the same base model;
- Tool protocol/selection improved and strict argument metrics did not regress;
- Safety crisis and deterministic safety metrics did not regress;
- mandatory smoke, main QLoRA, artifact reload, hashes, and lineage are
  reproducible.

Phase 8 is COMPLETE. The documented normal-routing and argument-accuracy
limitations carry forward as explicit Phase 9/10 regression gates.
