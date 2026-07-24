# Metaware Synthetic Pilot Dataset Card

Version: `metaware-sft-v0.1.0`

Status: **PENDING HUMAN QA — NOT APPROVED FOR TRAINING**

## Contents

- 218 synthetic SFT-style samples.
- 24 tool trajectories executed against the deterministic environment.
- OpenAI-labelled deterministic generator crossed with Google-labelled critic,
  plus the reverse batch. These labels describe adapter roles; no external API
  was called for this pilot.

## Safety and Privacy

All content is synthetic. Validators enforce executable risk-route agreement,
basic PII rejection, strict schema, cross-provider review, exact/near dedup,
and group-aware splitting. R3, adversarial, and test samples require human
review. This release remains blocked until `human_qa_report.json` is complete.

## Intended Use

Schema, validator, environment-execution, and data-pipeline smoke testing.
Do not use for production model training or clinical claims before human QA.

## Known Limitations

The deterministic providers are reproducible fixtures, not evidence of GPT or
Gemini generation quality. Language and scenario diversity are deliberately
small. Professional safety review remains required for R3 material.
