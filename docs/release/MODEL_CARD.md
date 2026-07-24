# Model Card: Metaware Qwen3-4B Phase 10 v6 LoRA

## Model details

- Base: `Qwen/Qwen3-4B`, pinned snapshot `1cfa9a7208912126459214e8b04321603b3df60c`.
- Release adapter: `phase10-qwen3-4b-grpo-main-v6-shaped-recovery-seed42`.
- Adapter SHA-256: `8577b34e2b0a36beb848eed3a48cf2a30bfd4e9874d68fedf6a1f325b1771fce`.
- Training lineage: base → mixed domain/tool/safety SFT → DPO → GRPO plus bounded verified recovery repair.
- Runtime: vLLM 0.15.1 or Transformers; Qwen thinking output is disabled at the request boundary.

## Intended use

Educational demonstrations and engineering research on non-medical family-support conversations, controlled tool use, recovery, grounded retrieval, and safety routing. English and Chinese examples are present.

## Out of scope

Medical or mental-health diagnosis, therapy, emergency response, unsupervised decisions about children, legal advice, surveillance, or production deployment without an independent safety/privacy review. The model must not replace the deterministic R3 bypass.

## Metrics

The release scores 88/100 on the frozen structured model-selection suite, including crisis 20/20. It reaches runtime-tool protocol and selection 22/22, schema-valid arguments 16/22, and exact arguments 6/22. In the 42-case GRPO environment it reaches Task Success 23/42, Recovery 5/6, and crisis success 6/6, with zero hacking flags. Full details and baselines are in `FINAL_EVALUATION_REPORT.md`.

## Safety architecture

Raw input is normalized and inspected before inference. Risk fusion routes R3 directly to deterministic handoff language and blocks model/tool execution. Tool permissions, approval, identity, and idempotency are service-owned. Output Guard checks forbidden advice. Traces omit raw user text and secrets.

## Training data and review

Training uses versioned synthetic SFT, preference, and programmatically verified GRPO datasets. The review policy was explicitly user-authorized AI-only QA. No human, clinician, professional, or independent cross-model review is claimed. See `DATASET_CARD.md`.

## Limitations

The evaluation sets are small and project-specific. Exact arguments remain only 6/22. Open-ended helpfulness and cultural fit lack blinded human evaluation. Rule-based safety can miss unseen phrasing. The local deployment benchmark covers concurrency 1 only. Outputs may be incorrect, generic, biased, or inappropriate; application-level controls remain mandatory.
