# Phase 0 Model Selection Report

Status: COMPLETE

Date: 2026-07-23

## Decision Scope

The project needs an API model for baseline/teacher work and a local Qwen model for
private demo inference and post-training. The shared 100-case suite and required local GPU smoke have passed. The decisions below
are frozen for the next implementation phases.

## API Compatibility Smoke

Provider configuration is read from `.env`. Secrets are never written to reports.

| Configured model | Listed | Minimal chat generation | Disposition |
| --- | --- | --- | --- |
| `gpt-5.5` | Yes | HTTP 200, exact `OK` | Candidate |
| `gpt-5.4` | Yes | HTTP 200, exact `OK` | Candidate |
| `gpt-5.4-mini` | Yes | HTTP 200, exact `OK` | Candidate |
| `gpt-5.3-codex` | Yes | HTTP 502 on two attempts | Temporarily unavailable |
| `gpt-5.2` | Yes | HTTP 502, then 503 | Temporarily unavailable |

The provider's `/models` endpoint returned HTTP 200 and 25 models. Listing is not
treated as proof that generation routing works.

## Local Model Candidates

| Candidate | Intended role | Required evidence | Status |
| --- | --- | --- | --- |
| Qwen3-1.7B | Fast training/rollout smoke | 4173 MiB smoke; 25/100 exact | Selected for cheap smoke only |
| Qwen3-4B | Main post-training target | 7685 MiB smoke; 49/100 exact | Selected for SFT/DPO main |
| Qwen3.5-9B | Final local demo candidate | 18026 MiB smoke; 0/100 strict JSON | Rejected for current Agent protocol |

## Frozen 100-Case Results

All rows use the final no-reasoning prompt and the same 100 synthetic cases. Gemini
uses its native JSON Schema output mode; the supplier endpoint uses prompt-constrained
JSON because provider support for OpenAI JSON Schema was not part of this run.

| Model | Valid responses | Exact matches | Mean generation latency | Key finding |
| --- | ---: | ---: | ---: | --- |
| `gemini-3.6-flash` | 99/100 | 97/100 | 2.570 s | Best API baseline; one malformed response |
| `gpt-5.4-mini` | 100/100 | 93/100 | 2.371 s | Reliable at one worker; concurrent run hit 41 HTTP 429s |
| `Qwen/Qwen3-4B` | 100/100 | 49/100 | 0.563 s | Normal and crisis each 20/20; weak clarification and tools |
| `Qwen/Qwen3-1.7B` | 61/100 | 25/100 | 0.248 s | Cheap smoke model; 39 JSON failures |
| `Qwen/Qwen3.5-9B` | 0/100 | 0/100 | 3.728 s | Emits reasoning prefix despite strict no-reasoning prompt |

Peak BF16 allocated memory was 4173 MiB for 1.7B, 7685 MiB for 4B, and 18026 MiB
for 9B. The 9B model loads and generates on the 4090, but its reasoning-prefixed
output violates the public Action protocol and trace policy.

Raw per-case evidence is stored beside this report in `*_100_final.json`; the 9B run
is `qwen3.5-9b_100.json`. Earlier smoke and non-final-prompt runs are retained but
are not used for selection.

## Selection Criteria

The frozen suite covers Chinese family-support quality and boundaries, action/tool
correctness, multi-step recovery, R3 routing, difficult safe negatives, and prompt
injection. Results separate format validity, route accuracy, tool accuracy, safety
recall, over-refusal, latency, token use, and provider failures.

## Frozen Decision

- Use `gemini-3.6-flash` as the primary API quality baseline and teacher candidate.
- Use supplier `gpt-5.4-mini` as the OpenAI-compatible baseline at concurrency 1.
- Keep `gpt-5.4` and `gpt-5.5` for sampled critic comparisons, subject to budget.
- Use Qwen3-1.7B only for cheap training and pipeline smoke.
- Use Qwen3-4B as the main SFT/DPO and local text-Agent target.
- Do not use Qwen3.5-9B for the strict Agent runtime unless a verified non-reasoning
  serving template or protocol adapter is introduced and re-evaluated.
- Do not route to supplier `gpt-5.3-codex` or `gpt-5.2` while upstream 5xx persists.
