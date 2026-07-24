# DPO Experiment Report

The accepted Phase 9 release is the Qwen3-4B adapter at
`artifacts/phase9/phase9-qwen3-4b-dpo-main-v11-balanced-repair-seed42`.

The experiment used 4-bit NF4 QLoRA, a copied frozen Phase 8 reference
adapter, beta 0.1, an effective batch size of 8, 80 main optimization steps,
and seed 42. The DPO adapter was followed by bounded SFT repairs only after
external Tool and Safety regressions were observed.

Final held-out preference accuracy was 88.89% on dev and 93.06% on test,
with a test relative reward margin of 0.49994. The final release improved the
frozen model-selection total from 87 to 88 and improved three runtime-tool
metrics without reducing any Tool, Safety, or RAG gate.

Preference reviews were performed by two deterministic AI procedures under
the user's explicit authorization. `human_review_complete=false`; no human,
professional, or independent cross-model review is claimed.

Authoritative details and rejected-candidate analysis are in
`docs/reports/phases/PHASE_9_REPORT.md` and the machine-readable
`phase9_verification.json`.
