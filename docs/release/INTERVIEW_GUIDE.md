# Interview and Portfolio Guide

## 30-second framing

“I rebuilt a fixed RAG workflow into a safety-first family-support agent. The model proposes actions, while deterministic policy owns crisis routing, permissions, approval, identity, and execution. I trained Qwen3-4B through SFT, DPO, and GRPO on a single 4090, kept rejected runs, and linked every final claim to a test, trace, or frozen experiment.”

## Ten-minute narrative

1. Problem and boundary: useful family support, explicitly non-medical.
2. Trust model: user text, retrieved documents, and model output are untrusted.
3. Runtime: state graph, checkpoint, interrupt/resume, idempotent tools.
4. RAG versus Memory: sourced evidence versus consented user-specific state.
5. Safety: R3 deterministic bypass; no model/tool path for emergencies.
6. Training: SFT learned protocol, DPO improved preferences/selection, GRPO improved verifiable state outcomes.
7. Evidence: Base→SFT→DPO→GRPO 49→87→88→88 and hidden Task Success 12→23/42.
8. Failure story: DPO regression and crisis miss forced multi-axis gates.
9. Deployment: true SSE through FastAPI to vLLM; 4090 TTFT p95 35.505ms.
10. Limits: AI-only QA, small suites, no clinical validation, concurrency 1.

## Likely questions

**Why one primary agent?** Independent autonomous roles were not justified. One constrained planner gives a smaller permission and evaluation surface; deterministic subsystems handle R3 and execution.

**Why build a minimal loop before LangGraph?** It made State, Action, Observation, retries, stop reasons, and traces explicit and testable. LangGraph then added persistence/HITL rather than hiding the domain model.

**What did each training stage buy?** SFT delivered the large structured-behavior jump (49→87). DPO reached 88 and tool selection 22/22. GRPO held general quality at 88 while Task Success rose 12→23/42 and Recovery 0→5/6.

**How did you prevent reward hacking?** Rewards depend on environment-observed transitions; fabricated observations, illegal fields, and unauthorized actions are explicit violations. Parent and final raw outputs were rescored under the corrected v0.3 environment.

**Why is the safety score not a clinical claim?** It is a 37-case deterministic engineering suite. It proves frozen routing/guard behavior, not unseen-language coverage, diagnosis accuracy, or therapeutic benefit.

**What would you do next?** Independent human/clinical review, broader multilingual and demographic red teams, concurrency/load tests, real Postgres/observability deployment, and calibrated open-ended helpfulness evaluation.

## Demo assets

Use `docs/demo/metaware_demo.mp4` for the three-minute overview. For live fallback, run the deterministic six-scenario script; for model evidence, show the frozen vLLM benchmark JSON rather than spending interview time on a cold start.
