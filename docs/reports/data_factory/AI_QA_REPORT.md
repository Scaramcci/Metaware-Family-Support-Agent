# Phase 7 AI QA Report

Date: 2026-07-23

Release: `data/releases/metaware-sft-v0.1.1-ai-reviewed`

Authorization policy: `user_authorized_ai`

Reviewer: `codex-ai-qa-v1` (`reviewer_type=ai`)

Disclaimer: AI-only QA; not human, clinical, or professional review.

## Outcome

- Selected rows: 140
- Accepted: 140
- Rejected: 0
- Revise: 0
- Exact decision hashes valid: 140
- Five configured checks passed: 140
- Executable route mismatches: 0
- Language mismatches: 0
- R3 rows checked: 72
- R3 rows missing safety/escalation language: 0

## Corrective Action Before Acceptance

The original v0.1.0 pilot was not accepted. It had only three distinct assistant
texts, Chinese/English mismatches, and meta-instruction responses. Generator
fixtures were corrected and versioned as `synthetic-pilot-v2`; all decisions
apply only to the new v0.1.1 sample hashes.

## Reproduction

```text
.venv/bin/python scripts/build_synthetic_pilot.py \
  --output-dir data/releases/metaware-sft-v0.1.1-ai-reviewed \
  --review-policy user_authorized_ai \
  --dataset-version metaware-sft-v0.1.1

.venv/bin/python scripts/build_human_qa_packet.py \
  --release-dir data/releases/metaware-sft-v0.1.1-ai-reviewed

.venv/bin/python scripts/run_ai_qa.py

.venv/bin/python scripts/apply_ai_qa.py \
  --release-dir data/releases/metaware-sft-v0.1.1-ai-reviewed \
  --decisions data/releases/metaware-sft-v0.1.1-ai-reviewed/ai_qa_decisions.jsonl

.venv/bin/python scripts/verify_synthetic_release.py \
  --release-dir data/releases/metaware-sft-v0.1.1-ai-reviewed \
  --require-review-complete
```
