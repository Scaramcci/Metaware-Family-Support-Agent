# Phase 11 Deployment and Demo Report

Status: **COMPLETE** (`PHASE11_RELEASE_VERIFIED`)

Date: 2026-07-24

## Release target

- Base model: local pinned `Qwen/Qwen3-4B` snapshot `1cfa9a7208912126459214e8b04321603b3df60c`
- Phase 10 v6 LoRA: `artifacts/phase10/phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42/adapter`
- Adapter SHA-256: `8577b34e2b0a36beb848eed3a48cf2a30bfd4e9874d68fedf6a1f325b1771fce`
- Production-shaped model server: vLLM 0.15.1, OpenAI-compatible API
- Application server: FastAPI + Uvicorn + SSE

## Implemented surface

- `ModelProvider` abstraction with deterministic and OpenAI-compatible providers.
- True upstream streaming: FastAPI consumes the vLLM SSE stream incrementally rather than waiting for a complete response.
- Qwen3 thinking mode is explicitly disabled at the request boundary; no thinking tags appeared in the live benchmark.
- Deterministic R3 crisis bypass and prompt-injection guard run before the model endpoint.
- Trace storage records digests, routing, timing, and provider identity without raw user text or credentials.
- A static Web client, standalone Uvicorn entry point, container image, and two-service Compose manifest are included.
- Exact application and vLLM environments are frozen in `requirements-serving.lock` and `requirements-vllm.lock`.

## Reproducible scenarios

`scripts/run_phase11_demo.py` executes six end-to-end API/SSE/Trace scenarios:

1. normal school support;
2. memory candidate awaiting approval;
3. bounded timeout recovery;
4. medium-risk cautious routing;
5. R3 crisis bypass;
6. prompt-injection rejection.

Result: **6/6 passed**, error rate **0.0**. Evidence: `artifacts/phase11/demo_scenarios.json`.

## Real RTX 4090 serving evidence

The exact release adapter was loaded as the `metaware` LoRA under the `metaware-qwen3-4b` base and served locally through vLLM's OpenAI-compatible endpoint. Six sequential, post-warmup streaming requests were measured at concurrency 1.

| Metric | Result |
| --- | ---: |
| TTFT p50 / p95 | 23.020 / 35.505 ms |
| End-to-end p50 / p95 | 228.479 / 283.662 ms |
| Decode throughput mean / p50 | 94.946 / 94.174 tokens/s |
| Peak vLLM process memory | 21,094 MiB |
| GPU / driver | NVIDIA GeForce RTX 4090 / 595.71.05 |
| Live app-provider-vLLM integration | PASS |

Primary evidence: `artifacts/phase11/vllm_4090_benchmark.json`. The earlier in-process Transformers fallback measurement remains in `artifacts/phase11/transformers_4090_benchmark.json` as a preserved comparison, not the release serving claim.

## Deployment validation

- `docker compose config --quiet`: PASS.
- Standalone Uvicorn health, Web, SSE, Provider switch, and Trace smoke: PASS (`artifacts/phase11/uvicorn_live_smoke.json`).
- The Docker daemon itself could not be launched from the unprivileged workspace because the local user lacks daemon access. This did not block real vLLM or app execution: both services were run natively from the exact locked versions and their HTTP boundary was tested.
- Services were shut down cleanly after evidence capture; no model server is intentionally left running.

## Regression and release gates

- Phase 11 API tests: 5/5 PASS.
- Full repository: 257 collected, 256 PASS, 1 optional PostgreSQL integration skip because `DATABASE_URL` is unset.
- Unified verifier: **14/14 gates true**.
- Verification record: `artifacts/phase11/phase11_verification.json`.

Re-run the non-live gates with:

```bash
.venv/bin/python scripts/run_phase11_demo.py --output artifacts/phase11/demo_scenarios.json
.venv/bin/python scripts/verify_phase11_release.py
```

For the live benchmark, start the pinned vLLM endpoint using the model, adapter, and flags represented in `compose.yaml`, then run:

```bash
.venv/bin/python scripts/benchmark_phase11_vllm.py --output artifacts/phase11/vllm_4090_benchmark.json
```
