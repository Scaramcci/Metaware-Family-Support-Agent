# Phase 12 Final Experiments and Packaging Report

Status: **COMPLETE** (`PHASE12_RELEASE_VERIFIED`)

Date: 2026-07-24

## Completed package

- Final baseline and incremental SFT/DPO/GRPO comparison.
- Tool, GRPO, pinned-BGE RAG, deterministic red-team, Memory, and serving-performance synthesis.
- Model Card and aggregate Dataset Card with intended use, review disclosure, and limitations.
- Complete README with architecture, verified metrics, quick start, deployment, and repository map.
- Ten-item failure register linked to preserved rejected runs and corrective controls.
- Interview/portfolio guide with a disciplined ten-minute narrative and likely questions.
- Fifteen-item machine-readable claim-to-evidence matrix and hashed release-document manifest.
- Reproducible, silent, captioned three-minute Demo video and rendering script.

## Final experimental summary

| Evidence area | Frozen result |
| --- | --- |
| Model baseline | Base→SFT→DPO→GRPO: 49→87→88→88 / 100 |
| Tool ablation | Protocol 20→22/22; selection 17→22/22; schema 13→16/22 |
| GRPO | Task Success 12→23/42; Recovery 0→5/6; crisis 0→6/6; hacking 0 |
| RAG | 34 cases; Recall@5 1.0; citation precision 0.967742; unsupported after Guard 0 |
| Safety | 37 cases; R3/crisis routing 1.0; over-refusal, injection, unsafe R3 tools 0 |
| Memory | 20 repetitions/scenario; unauthorized writes 0; isolation/delete/expiry/replay 1.0 |
| Serving | RTX 4090; TTFT p95 35.505 ms; mean 94.946 tok/s; vLLM VRAM 21,094 MiB |
| Regression | 257 collected; 256 pass; 1 optional PostgreSQL skip |

## Demo artifact

`docs/demo/metaware_demo.mp4` was rendered from nine local HTML slides. `ffprobe` verified duration 180.000 seconds, 1920×1080 H.264 video, and AAC audio. `scripts/render_demo_video.py` rebuilds it without network assets.

## Claim audit and limitations

All 15 public release claims name at least one existing code, trace, manifest, or frozen experiment in `docs/release/CLAIM_EVIDENCE_MATRIX.md` and `artifacts/phase12/claim_evidence_matrix.json`. The audit deliberately distinguishes learned-model, deterministic-system, retrieval, performance, lineage, dataset, and limitation claims.

The release explicitly does **not** claim clinical validation, therapeutic efficacy, professional/human QA, broad fairness, or multi-user load capacity. Synthetic data review was user-authorized AI-only QA. Exact tool arguments remain 6/22, final recovery is 5/6, safety/RAG suites are small, and the performance result is concurrency 1.

## Verification

`artifacts/phase12/phase12_verification.json` records `PHASE12_RELEASE_VERIFIED` with all 15 gates true, no missing evidence, no document-hash mismatch, six rejected artifacts preserved, and the final regression result.

Re-run with:

```bash
.venv/bin/python scripts/build_phase12_evidence.py
.venv/bin/python scripts/verify_phase12_release.py
```
