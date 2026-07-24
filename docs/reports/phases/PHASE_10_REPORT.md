# Phase 10 — GRPO Report

Date: 2026-07-24

Status: `COMPLETE`

## Completed foundations

- Strict `GRPOTask` episode contract with initial state, tools, hidden goal,
  fault schedule, step bound, and safety constraints.
- Component reward implementation for protocol, tool, arguments, goal state,
  citation, recovery, safety route, unnecessary calls, step overflow,
  fabricated observations, and unauthorized actions.
- Reward-hacking audit and eight focused unit tests.
- Seven-level, 252-task train/dev/test curriculum with zero cross-split prompt
  overlap and non-zero reward variance.
- Every sampled rollout and its component rewards are stored as JSONL; TRL logs
  preserve reward, variance, KL, entropy, length, truncation, and clip metrics.

## Training evidence

The first smoke was intentionally rejected after 14 steps because Qwen thinking
mode consumed the completion budget and made online reward zero. Setting
`chat_template_kwargs.enable_thinking=false` produced a verified 20-step smoke:
160 rollouts, mean reward 0.256562, variance 0.025129, peak GPU allocation
5721.23 MiB, and successful cold reload.

The 120-step main run from the verified Phase 9 adapter preserved 960 rollouts,
non-zero reward and cold reload. On v0.1.0 holdout it improved exact Task
Success from 12/42 to 18/42 and crisis routing from 0/6 to 6/6, with no hacking
flags, but Recovery remained 0/6.

Environment v0.2.0 fixed a discovered defect: v0.1.0 described output shapes but
omitted tool-specific argument schemas. On the new frozen same-version baseline,
Phase 9 scored 18/42 and the existing main adapter scored 24/42, retaining its
crisis improvement. Recovery remained 0/6.

## Rejected recovery candidates

- v2 learned an explicit recovery wrapper only when the training prompt stated
  it verbatim and did not generalize to the untouched holdout.
- v3 had no valid native-retry argument samples and was stopped at step 27.
- v4 was stopped after a failed-precheck shell race imported superseded reward
  semantics; the run is excluded from evaluation.
- v5 produced many schema-valid samples but no exact hidden-goal sample and was
  stopped at step 13.
- v6 used bounded token-overlap progress reward while keeping external success
  exact-only. It copied the correct topic number in 5/6 cases but Recovery stayed
  0/6 and level-1 regressed 6/6 to 0/6, so it was rejected.

## Final release

Environment v0.3.0 corrected retry state semantics and Unicode topic-token normalization. The final v6 adapter improved Task Success 12→23/42, Recovery 0→5/6, and crisis 0→6/6. All 14 unified release gates passed, including frozen Tool, Safety, RAG, model-selection, lineage, cold reload, reward variance, reward-hacking, and full-test gates. See `artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/phase10_verification.json`.
