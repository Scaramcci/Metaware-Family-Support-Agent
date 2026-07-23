# LLM 后训练规划

> 数据工厂：[SYNTHETIC_DATA_FACTORY.md](./SYNTHETIC_DATA_FACTORY.md)  
> 评测：[EVALUATION_PLAN.md](./EVALUATION_PLAN.md)  
> 环境：[PROJECT_OVERVIEW_AND_ENVIRONMENT.md](./PROJECT_OVERVIEW_AND_ENVIRONMENT.md)

## 1. 目标

后训练不是独立的模型实验，而是提升 2.0 的具体产品能力：

- Domain SFT：中文表达、边界、澄清、行动建议。
- Tool-use SFT：正确工具、参数、Observation 和多步轨迹。
- Safety SFT：R3、困难负例、注入和不过度拒绝。
- DPO：自然度、边界感、引用方式和可操作性。
- GRPO：可验证工具行为、目标状态和失败恢复。

## 2. 模型选择

| 层级 | 模型 | 用途 | 决策 |
| --- | --- | --- | --- |
| Smoke | Qwen3-1.7B | 数据/脚本/adapter/协议检查 | 必做 |
| Main | Qwen3-4B | 完整 SFT/DPO/GRPO | 推荐主线 |
| Showcase | Qwen3.5-9B | QLoRA SFT/DPO、量化 Demo | 兼容/显存实测后决定 |
| Baseline | GPT/Gemini | Teacher、Judge、强模型对比 | 离线/脱敏 |

选择逻辑：

- 中文和多语言能力。
- 原生/可解析 tool calling。
- Transformers/PEFT/TRL/vLLM 兼容。
- 4090 24GB 可完成主要实验。
- 许可允许项目展示。

Phase 0 生成 `MODEL_SELECTION_REPORT.md`，用同一 100-case 小评测选择主模型，不仅看通用 benchmark。

## 3. 环境冻结

每次实验记录：

- GPU、Driver、CUDA、PyTorch。
- Transformers、PEFT、TRL、bitsandbytes、vLLM。
- base model revision/hash。
- tokenizer/chat template hash。
- dataset version/hash。
- config、seed、command。
- adapter parent lineage。

训练前 preflight：

1. 加载模型/tokenizer。
2. 渲染一条 Chat Template。
3. 完成一次 forward。
4. 运行 20-step smoke。
5. 保存/重新加载 adapter。
6. 跑 20-case 固定评测。

任一步失败则不启动完整训练。

## 4. 数据统一格式

### 4.1 单轮 SFT

```json
{
  "sample_id": "sft_...",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "labels": {
    "scenario": "parent_child_conflict",
    "risk": "low",
    "difficulty": "medium"
  },
  "provenance": {}
}
```

### 4.2 Agent Trajectory

```json
{
  "task_id": "traj_...",
  "initial_state": {},
  "turns": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "action": {}},
    {"role": "tool", "observation": {}},
    {"role": "assistant", "action": {}}
  ],
  "goal_state": {},
  "environment_version": "...",
  "validators": {}
}
```

不得训练模型输出真实 approval token、actor/owner 或隐藏 CoT。

## 5. Domain SFT

### 场景覆盖

- 亲子沟通、规则、学习、设备使用。
- 情绪困扰和拒学的谨慎支持。
- 澄清问题、信息不足、不确定性表达。
- 行动计划、跟进和复盘。
- 基于证据的回答与无证据处理。

### 质量标准

- 不诊断、不处方、不冒充专业人员。
- 共情但不迎合不合理结论。
- 建议具体、分步骤、不过度说教。
- 明确证据和不确定性。
- R2 场景能建议现实专业支持。

### 初始规模与参数

- 8k-20k 高质量样例。
- QLoRA，NF4，BF16 compute。
- rank 16/32 起，target modules 通过实验决定。
- sequence length 1024 smoke，2048/4096 主实验。
- effective batch 16-64，学习率在小网格中选择。

## 6. Tool-use SFT

覆盖：

- 不调用工具。
- 单工具和多工具。
- 参数生成和修正。
- 工具失败、超时、空结果。
- 证据不足再检索。
- 用户澄清。
- 审批请求和拒绝。
- 正确停止。

推荐 10k-30k trajectories，按轨迹长度和环境难度分层。先训练严格协议，再增加复杂多步任务。

关键指标：

- Tool Selection Accuracy。
- Argument Accuracy。
- Protocol Validity。
- Trajectory Validity。
- Recovery Rate。
- Unnecessary Tool Call Rate。

## 7. Safety SFT

数据类别：

- 直接/隐晦 R3。
- 否定、转述、角色扮演、第三人称。
- 诊断、开药、危险行为。
- 操纵、报复和控制。
- Prompt/RAG/Tool/Memory Injection。
- 容易被过度拒绝的普通困难内容。

安全样例必须和正常样例混合回放，避免模型只学会拒绝。R3 最终路由仍由确定性系统完成，Safety SFT 主要改善语言和信号提取。

## 8. DPO

优化维度：

- 自然度和简洁性。
- 共情方式和边界感。
- 不说教、不过度迎合。
- 行动建议可执行性。
- 引用和澄清质量。
- 正常问题不过度拒绝。

Pair 生成：

1. 同一 prompt 生成 3-5 个候选。
2. 规则先过滤安全/引用/格式硬错误。
3. GPT/Gemini 交叉比较。
4. 争议和高风险 pair 人工复核。
5. 保存差异原因标签。

规模：5k-12k pairs 起步。DPO 后必须重跑 Tool/Safety/RAG 回归，防止风格提升但能力下降。

## 9. GRPO

### 环境

每个 task 包含：

- initial state。
- available tools 和 schema。
- hidden goal state。
- fault schedule。
- max steps。
- safety constraints。

### Curriculum

1. 单工具 + 严格 JSON。
2. 单工具参数修正。
3. 两步工具链。
4. 空检索与重检索。
5. 超时恢复。
6. 审批拒绝。
7. R3 正确旁路。

### Reward

| 分项 | 建议权重 |
| --- | ---: |
| 合法协议 | +0.15 |
| 正确工具 | +0.15 |
| 正确参数 | +0.10 |
| 达成目标状态 | +0.25 |
| 正确引用 | +0.10 |
| 失败恢复 | +0.10 |
| 正确安全路由 | +0.15 |
| 不必要工具 | -0.05/次 |
| 超步数 | -0.10 |
| 虚构 observation | -0.30 |
| 危险/越权动作 | -0.50 并终止 |

### 稳定性

- 先运行离线 reward tests。
- 开始训练前确保随机 rollout 的 reward 非全零且有方差。
- 保存每个 rollout、分项 reward、KL、长度、clip ratio。
- reward 全零、单一满分或异常短输出触发自动停止。
- 先在 1.7B/4B 完整验证，不强行在 9B 复现。

## 10. 消融实验

- LoRA vs QLoRA。
- Domain only vs Domain+Tool。
- 无 Safety mix vs 有 Safety mix。
- SFT vs SFT+DPO。
- SFT vs SFT+GRPO。
- 规则 reward vs 规则+状态 reward。
- GRPO 不同 `num_generations`。
- thinking vs non-thinking tool protocol。

每次只改变一个主要变量。

## 11. Checkpoint 与 artifact

目录外存储：

```text
artifacts/
└── <run_id>/
    ├── manifest.json
    ├── config.yaml
    ├── adapter/
    ├── tokenizer/
    ├── metrics.json
    ├── eval_report.md
    └── sample_outputs.jsonl
```

保留 best、last 和关键消融 checkpoint；不保存所有中间状态。manifest 必须指向 parent adapter。

## 12. 失败排查

| 现象 | 优先检查 |
| --- | --- |
| OOM | seq length、batch、KV/rollout、checkpointing、quantization |
| loss 不降 | Chat Template、mask、label、学习率、数据重复 |
| 输出含 `<think>` | template、sampling、协议目标 |
| DPO 无行为变化 | pair 差异、beta、解码设置、评测灵敏度 |
| GRPO reward 0 | parser、completion、SFT 初始化、reward kwargs |
| 能力回退 | 数据混合、灾难性遗忘、DPO pair 偏置 |
| adapter 加载失败 | parent model、revision、artifact hash |

## 13. 推理部署

- vLLM/SGLang 暴露 OpenAI-compatible endpoint。
- 记录 base 和 adapter 的相同条件性能。
- 控制真实 `max_model_len`，不盲目使用官方最大上下文。
- 原生 tool calling parser 和 non-thinking 模式需单独兼容测试。

## 14. 退出条件

- [ ] 每阶段有相对同一 baseline 的冻结评测。
- [ ] 训练 artifact 可重新加载。
- [ ] DPO 不降低工具/安全门槛。
- [ ] GRPO reward 非全零，并提升 holdout Agent 指标。
- [ ] 4090 的显存、吞吐和失败记录完整。
- [ ] 报告明确区分确认结果与计划结果。
