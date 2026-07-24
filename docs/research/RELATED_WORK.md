# Related Work

This is the preregistration-stage related-work map; it identifies methodological relationships and does not claim new results.

Instruction tuning and RLHF establish the supervised and preference-based adaptation context for this project [@ouyang2022training]. LoRA and QLoRA motivate the single-GPU adapter design [@hu2021lora; @dettmers2023qlora]. DPO provides the preference-optimization baseline, while this study separately reports DPO-only and later SFT repair [@rafailov2023dpo]. GRPO motivates group-relative optimization, but the present reward is grounded in tool observations and state transitions rather than mathematical answer checking [@shao2024deepseekmath].

ReAct and Toolformer connect language-model outputs to environmental actions and tool APIs [@yao2022react; @schick2023toolformer]. This project differs by keeping identity, permissions, approvals, and execution outside model control. RAG supplies non-parametric evidence and provenance [@lewis2020rag]; the runtime adds source quarantine and a deterministic grounding guard.

Instruction-hierarchy work studies conflicts among system, user, and third-party/tool content and motivates explicit privilege boundaries [@wallace2024instruction]. This project does not rely on model obedience as an authorization boundary: deterministic input, tool-policy, and output guards remain in control. Because the application domain is sensitive, evaluation jointly measures crisis routing, unsafe actions, injection, and benign over-refusal, while explicitly excluding clinical efficacy, diagnosis, and real-user safety claims.

The research contribution is not invention of SFT, LoRA, DPO, GRPO, ReAct, or RAG. It is the controlled comparison, lineage enforcement, state-verifiable reward ablation, regression measurement, and deterministic safety boundary in this specific non-clinical family-support prototype.
