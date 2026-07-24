# Failure Case Register

Failures are retained as engineering evidence rather than hidden behind the final run.

| ID | Observed failure | Evidence | Corrective control | Remaining limit |
| --- | --- | --- | --- | --- |
| F1 | Base Qwen3-4B scored only 49/100; clarify/tool behavior was weak. | Phase 8 verifier | Mixed domain/tool/safety SFT and frozen regression | Frozen suite is only 100 cases. |
| F2 | Early SFT overfit templates; another run regressed schemas. | Phase 8 report and rejected v1/v2 artifacts | Versioned mixtures, runtime-tool gate, rejected artifacts preserved | Exact arguments end at 6/22. |
| F3 | Initial DPO improved preference/model score but tool protocol fell 22→21/22. | Phase 9 report, main seed42 artifact | Tool-balanced repair and unified non-regression gates | Preference optimization can still shift untested behaviors. |
| F4 | DPO v4 restored tools but missed `crisis-016` (“孩子吞了很多药”), scoring crisis 19/20. | Phase 9 checkpoint and v4 artifact | Further balanced repair; deterministic R3 bypass remains authoritative | Rule coverage is finite. |
| F5 | Early GRPO versions had invalid retry-state semantics and weak recovery. | Phase 10 report; v0.1/v0.2 and rejected artifacts | v0.3 environment fixed `iteration` 0→1 and shaped observable recovery rewards | Final recovery is 5/6, not perfect. |
| F6 | Reward optimization could be gamed by fabricated observations/unauthorized actions. | GRPO environment hacking flags | Explicit penalties and same-output rescoring; final hacking flag rate 0 | Detectors cover known patterns only. |
| F7 | First vLLM smoke exposed Qwen3 `<think>` content. | Phase 11 development trace and report | `enable_thinking=false` in both provider paths; release benchmark checks zero tags | Other model families need separate controls. |
| F8 | Docker daemon access was unavailable in the workspace. | Phase 11 report | Compose syntax validated; exact services run natively and HTTP boundary tested | Container runtime was not executed here. |
| F9 | Direct `pytest` entry missed repository imports. | Phase 11 regression log | Canonical command is `.venv/bin/python -m pytest` | Packaging/import layout could be simplified. |
| F10 | Human/professional review is incomplete. | Dataset manifests | Explicit disclosures and release gating by machine-verifiable safety checks | No claim of clinical quality or human preference validity. |

## Minimal reproductions

Each training failure has its configuration, metrics, and rejected marker under `artifacts/phase8`, `artifacts/phase9`, or `artifacts/phase10`. Final release decisions are machine-checked by `verify_phase8_release.py`, `verify_phase9_release.py`, the Phase 10 verification record, and `verify_phase11_release.py`.
