# Confirmatory Study v1 Preregistration

Status: **PREREGISTERED — no confirmatory run has started**  
Protocol: `configs/research/confirmatory_v1.yaml`  
Frozen exploratory baseline: `0f2c103bc4c263193086d5426159cbe81ad28782`

## Boundary

Phase 0–12 and the existing frozen-100 suite are an exploratory engineering study and a development/release gate. They are not confirmatory evidence. Confirmatory v1 uses new run IDs, manifests, data versions, output hashes, and reports. Existing reports and artifacts are never overwritten.

The sealed-test content is held by the project owner outside this repository. Its status is `PENDING`; only its future import manifest and hash may be recorded before the one-time evaluation. Human evaluation is also `PENDING` and non-blocking for publication, but no claim requiring human judgment may be made until it is completed.

## Research questions and hypotheses

- RQ1/H1–H3 isolate changes from prompt-only, SFT, DPO-only, and bounded SFT repair.
- RQ2/H4 compares format-only rewards with tool, state-transition, recovery, and safety-aware rewards.
- RQ3/H2–H5 tests regression and reward hacking outside directly optimized metrics.
- RQ4/H6 compares model-only and deterministic-guard behavior across T0–T6.

The exact treatment lineage, primary metrics, comparisons, and statistical tests are normative in the YAML protocol. T3 and T5 must be evaluated and frozen before T4 and T6 are created.

## Data and stopping rules

Data roles are `train`, `dev`, `release_gate`, `sealed_test`, and `human_eval`. Grouped templates and entity variants cannot cross roles. Exact, normalized, and semantic duplicate checks must pass before training. The release gate may guide model selection and is therefore not an unseen test.

Tier A uses Qwen3-1.7B with seeds 17, 42, and 73. Tier B uses Qwen3-4B with seed 42 as a single-run confirmation unless later amended before training. Training budgets and decoding settings must be frozen per comparison. Runs stop only for the declared step budget, non-finite loss/reward, lineage/preflight failure, hardware failure, or a documented safety gate. Failed runs remain in the ledger.

## Statistical plan

Proportions use 95% Wilson intervals. Paired binary comparisons use exact McNemar tests. Multi-seed results report mean, standard deviation, and a 10,000-resample bootstrap 95% interval. Primary hypotheses use Holm correction at alpha 0.05. Reports include sample counts, absolute differences, effect sizes, uncertainty, and unsupported hypotheses—not p-values alone.

## Change control

Protocol changes before training require a new committed config hash and changelog entry. Viewing or using sealed content early invalidates the test version. A software defect discovered after sealed evaluation requires disclosure and a new sealed-test version; the original result remains preserved.
