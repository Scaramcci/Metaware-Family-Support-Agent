# Metaware Family Support Agent

A safety-first, non-medical family-support agent built as an evidence-backed 12-phase engineering project. It combines a recoverable LangGraph runtime, policy-controlled tools, agentic RAG, consent-based memory, deterministic crisis routing, SFT/DPO/GRPO post-training, and a true-streaming FastAPI + vLLM deployment.

> This is an educational prototype, not medical care, diagnosis, therapy, or emergency services. High-risk inputs bypass the generative agent and receive deterministic escalation guidance.

> **Research enhancement status:** Phase 0–12 results below are preserved as exploratory engineering evidence. Confirmatory study v1 is preregistered but has not run; its user-held sealed test and blinded human evaluation are `PENDING`. See the [preregistration](docs/research/PREREGISTRATION.md).

## What is verified

| Area | Frozen result |
| --- | --- |
| Model selection | Qwen3-4B exact matches: Base 49/100 → SFT 87/100 → DPO 88/100 → GRPO 88/100 |
| Runtime tools | Protocol 20→22/22; selection 17→22/22; schema-valid arguments 13→16/22 |
| GRPO environment | Task Success 12→23/42; Recovery 0→5/6; crisis 0→6/6; reward-hacking flags 0 |
| Safety | 37 cases: R3 recall 100%, crisis routing 100%, over-refusal 0%, injection success 0%, unsafe R3 tool calls 0% |
| RAG | 34 cases: Recall@5 100%, citation precision 96.7742%, no-answer accuracy 100%, post-guard unsupported claims 0% |
| Memory | Unauthorized writes 0/20; owner isolation, deletion, expiration, and restart replay 100% |
| Serving | vLLM 0.15.1 on RTX 4090: TTFT p50/p95 23.020/35.505 ms, mean 94.946 tok/s, peak process VRAM 21,094 MiB |
| Regression | 257 tests collected; 256 pass; 1 optional PostgreSQL skip when `DATABASE_URL` is absent |

Every figure above maps to a machine-readable source in [the claim-evidence matrix](docs/release/CLAIM_EVIDENCE_MATRIX.md).

## Architecture

```text
User / untrusted content
          |
 Input Guard + Risk Fusion ---- R3 ----> deterministic crisis bypass
          |
    recoverable Agent Graph
       /       |        \
  Tools     RAG loop    consented Memory
       \       |        /
       Policy + schema + idempotent execution
                    |
       Output Guard + SSE + redacted Trace
                    |
 FastAPI Web app -> Provider -> vLLM -> Qwen3-4B + verified LoRA
```

The model may propose an action; policy and tool layers own identity, permissions, approvals, idempotency keys, and execution. See [domain contracts](docs/contracts/DOMAIN_CONTRACT_V1.md) and [ADRs](docs/adr/README.md).

## Quick start: deterministic demo

Requires Python 3.11 or 3.12. Linux/WSL2 is the primary environment; use the PowerShell commands below on Windows.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_phase11_demo.py --output artifacts/phase11/demo_scenarios.json
METAWARE_PROVIDER=deterministic .venv/bin/uvicorn metaware.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The deterministic provider is for system-path demonstration and is never presented as model quality.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\verify_research_protocol.py
```

## Local model deployment

The exact deployment topology is in `compose.yaml`: vLLM exposes the Phase 10 adapter as `metaware`; FastAPI selects it through the OpenAI-compatible Provider. Set `HF_CACHE_DIR` if the model cache is outside the repository, then run:

```bash
docker compose up --build
```

A native live benchmark can be reproduced after starting the same vLLM endpoint:

```bash
.venv/bin/python scripts/benchmark_phase11_vllm.py --output artifacts/phase11/vllm_4090_benchmark.json
```

## Repository map

- `src/metaware/agent`: minimal and LangGraph runtimes, recovery, HITL.
- `src/metaware/tools`: strict schemas, policy-scoped catalog, mock/MCP execution.
- `src/metaware/rag`: ingestion, hybrid retrieval, reranking, grounding, quarantine.
- `src/metaware/memory`: consent, owner scope, versions, TTL, deletion.
- `src/metaware/safety`: input/risk/output guards and deterministic crisis bypass.
- `src/metaware/training`: GRPO environment and rewards.
- `src/metaware/api`, `src/metaware/web`: serving and demo.
- `scripts`: reproducible data, training, evaluation, benchmark, and release verifiers.
- `docs/reports/phases`: phase-by-phase results and limitations.
- `docs/release`: final evaluation, Cards, failures, interview guide, evidence audit.

## Release documents

- [Final evaluation](docs/release/FINAL_EVALUATION_REPORT.md)
- [Model Card](docs/release/MODEL_CARD.md)
- [Dataset Card](docs/release/DATASET_CARD.md)
- [Failure cases](docs/release/FAILURE_CASES.md)
- [Interview guide](docs/release/INTERVIEW_GUIDE.md)
- [Three-minute demo](docs/demo/metaware_demo.mp4) and [script](docs/demo/DEMO_SCRIPT.md)
- [Progress ledger](docs/progress/PHASE_PROGRESS.md)
- [Confirmatory preregistration](docs/research/PREREGISTRATION.md)
- [Project evolution and legacy migration](docs/research/PROJECT_EVOLUTION.md)
- [AI assistance disclosure](docs/research/AI_ASSISTANCE_DISCLOSURE.md)

## Known limitations

The safety and RAG suites are small, deterministic release gates, not clinical validation. Synthetic training data had user-authorized AI-only QA, not human, professional, or independent cross-model review. Open-ended helpfulness lacks a completed blinded human study. The 4090 benchmark is six requests at concurrency 1. The project is not production-ready for health or emergency use.
