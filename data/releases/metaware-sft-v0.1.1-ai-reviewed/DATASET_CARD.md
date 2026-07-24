# Metaware Synthetic Pilot Dataset Card

Version: `metaware-sft-v0.1.1`

Status: **USER-AUTHORIZED AI QA COMPLETE — APPROVED FOR EXPERIMENTAL NON-CLINICAL TRAINING**

## Contents

- 218 synthetic SFT-style samples.
- 24 tool trajectories executed against the deterministic environment.
- Corrected bilingual response fixtures using prompt version `synthetic-pilot-v2`.

## Review Policy

The project owner explicitly authorized Codex to perform the release QA instead
of human reviewers. The review is recorded as AI-only and must not be represented
as human, clinical, or professional validation. All R3, adversarial, and test
rows, plus the deterministic ordinary sample, remain in the review queue.

## Safety and Privacy

All content is synthetic. Validators enforce risk-route agreement, PII rejection,
strict schema, cross-provider review, deduplication, and group-aware splitting.
The AI reviewer checks taxonomy/route, forbidden advice, PII,
helpfulness/language, and invented tool observations against the exact sample
hash.

## Intended Use

Experimental, non-clinical training and pipeline evaluation after the AI QA gate
passes. This release makes no claim of human or professional safety review.

## Known Limitations

The deterministic providers are reproducible fixtures, not evidence of external
GPT or Gemini generation quality. Scenario diversity is deliberately small, and
AI review cannot substitute for qualified professional validation in deployment.

## Completed Review Evidence

- 140/140 selected rows reviewed.
- Decisions: {'accept': 140}.
- Reviewer type: AI (`codex-ai-qa-v1`).
- Human/professional review: not performed.
