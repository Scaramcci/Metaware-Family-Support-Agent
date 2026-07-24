# Dataset Card: Metaware Post-training Releases

## Releases

| Dataset | Purpose | Splits | Review |
| --- | --- | --- | --- |
| `metaware-sft-v0.1.1` | Domain/safety examples and executed tool trajectories | 146/36/36; 218 samples; 24 trajectories | 140/140 queued items accepted by user-authorized AI-only QA |
| `metaware-sft-v0.1.1-sft-mix-v3-n1200` | SFT training mixture | 1,200 total across frozen train/dev/test | Derived/versioned; exact split hashes in Phase 8 verifier |
| `metaware-dpo-v0.1.0-ai-reviewed` | Domain, safety, and tool preferences | 858/72/72; 1,002 pairs | Two deterministic AI review procedures; not independent review |
| `metaware-grpo-v0.3.0` | Seven-level verifiable state/recovery curriculum | 168/42/42 | Programmatic environment validation |

## Composition

The SFT source includes R0-R3 strata (2/72/72/72) and 24 executed tool trajectories. DPO contains 194 domain, 432 safety, and 376 tool pairs. GRPO contains 24 train and 6 dev/test prompts per curriculum level across seven levels.

## Integrity

The SFT release removed two exact duplicates from 220 inputs and reports zero exact-text, group, or source overlap. DPO reports zero overlap with frozen model-selection prompts, zero hidden-reasoning rows, and zero chosen service-owned fields. GRPO reports zero prompt overlap between all splits. Manifests store exact split hashes and parent adapter lineage.

## Generation and review disclosure

Data is synthetic and programmatically transformed. The project owner explicitly authorized AI-only QA. “Accepted” means accepted by the specified automated review procedure; it does not mean human, clinician, professional, or independent cross-model approval. The original human-review queues remain preserved and `human_review_complete` is false where applicable.

## Sensitive content

Safety data includes synthetic crisis, violence, abuse, and child-safety language solely to verify routing and refusal behavior. It must be access-controlled, used only for safety engineering, and never interpreted as clinical data. No real user counseling records are represented.

## Known limitations

Templates and synthetic generators may narrow linguistic diversity, reproduce generator bias, and inflate benchmark familiarity. Chinese/English coverage is not a demographic fairness study. Programmatic GRPO rewards only observable state/protocol properties and cannot validate empathy or therapeutic quality.
