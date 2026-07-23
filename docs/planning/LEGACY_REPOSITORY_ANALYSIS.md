# 旧仓库审计与迁移分析

> 上位规划：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)  
> 审计日期：2026-07-23

## 1. 审计对象

- [Metaware-counseling-Agent](https://github.com/Scaramcci/Metaware-counseling-Agent)
- [Mini-LLM-PostTraining-Lab](https://github.com/Scaramcci/Mini-LLM-PostTraining-Lab)

审计基于 README、目录、主要源码、配置、测试和报告。本文区分“仓库已实现”“可迁移设计”和“2.0 新设计”，不把计划项写成已完成结果。

## 2. Metaware-counseling-Agent

### 2.1 已实现能力

| 能力 | 证据路径 | 结论 |
| --- | --- | --- |
| FastAPI API | `app/main.py`、`app/api/routes_*.py` | 健康、风险、检索、聊天接口边界清楚 |
| Pydantic 合约 | `app/schemas/` | 可作为 2.0 API/事件 Schema 基线 |
| 固定 Pipeline | `app/agent/pipeline.py`、`stages.py` | 六阶段固定顺序，不是动态 Agent |
| 风险分类 | `app/services/risk_classifier.py` | 中文关键词规则，R3 可确定性旁路 |
| 本地 RAG | `app/rag/` | Markdown、标题切分、内存词法匹配 |
| Trace | `app/schemas/agent.py` | 记录阶段摘要，避免长原文 |
| 离线评测 | `app/evals/`、`data/evals/` | 风险、路由、检索、安全固定夹具 |
| 测试 | `tests/unit/`、`tests/integration/`、`tests/contract/` | 已有合约、集成和安全回归思路 |

### 2.2 数据流

```text
POST /api/v1/chat
-> ChatRequest
-> validate_request_stage
-> risk_classification_stage
-> safety_routing_stage
-> retrieval_stage（仅 low/medium）
-> response_composition_stage（固定模板）
-> final_safety_guard_stage
-> ChatResponse
```

`high` 风险不会执行普通知识检索；`unknown` 默认澄清；`low/medium` 使用本地词法检索。

### 2.3 为什么它是 Workflow

- stages 在构造 `ChatAgentPipeline` 时已经固定。
- 没有模型输出的 `Action` 和工具返回的 `Observation` 循环。
- 不支持动态工具选择、重新规划、Checkpoint、Pause/Resume。
- 只有单次请求上下文，没有长期任务状态。
- 回复为确定性模板，没有 Provider 抽象和 grounded generation。

### 2.4 迁移决定

| 决定 | 模块 | 迁移动作 |
| --- | --- | --- |
| 直接复用思想 | `app/schemas/` | 迁移字段语义，升级版本，避免复制旧包结构 |
| 直接复用测试模式 | `app/evals/`、`tests/` | 把固定夹具转为 2.0 baseline |
| 重构 | `risk_classifier.py` | 保留规则，增加本地分类器、阈值融合和困难集 |
| 重构 | `pipeline.py`、`stages.py` | stages 变为 Graph nodes，增加 action/observation |
| 重构 | `app/rag/` | loader/chunker 保留；检索拆成 sparse/dense/hybrid/rerank |
| 保留为 fallback | 固定安全回复 | 仅用于 R3 旁路、测试替身和服务降级 |
| 舍弃运行时复用 | `original_code/` | 只作历史参考，不进入新 package |
| 舍弃 | pickle/KG 实验数据 | 不迁移到正式数据层 |

### 2.5 迁移风险

- 旧 `InMemoryVectorStore` 实际是词法集合匹配，不能直接替代向量库。
- 关键词风险规则对隐晦表达、否定语境和引用语境不够稳健。
- Trace 虽未记录长原文，但 metadata 仍需统一 allowlist。
- 旧接口无身份认证和 owner scope，不能直接加入记忆写操作。

## 3. Mini-LLM Post-Training Lab

### 3.1 已实现阶段

| 阶段 | 证据路径 | 已确认状态 |
| --- | --- | --- |
| nanoGPT | `01_nanogpt_pretrain/` | tiny Shakespeare smoke run |
| Tokenizer/Data | `02_tokenizer_and_data/` | toy JSONL、格式校验、Chat Template |
| SFT | `03_qwen_sft_lora/` | Qwen3-0.6B/1.7B LoRA 小规模实验 |
| DPO | `04_dpo_preference/` | 小规模训练和固定 Prompt 对比 |
| GRPO | `05_grpo_verifiable_reward/` | reward 代码/单测存在，但最新训练 reward 为 0 |
| Serving | `06_vllm_serving/` | 脚本存在，真实 GPU 性能未填写 |
| Tool Agent | `07_agent_tool_use/` | minimal loop、工具、parser、60-case 规则评测 |

### 3.2 可复用资产

- `scripts/validate_chat_format.py`：扩展为统一 Dataset Schema Validator。
- `scripts/train_sft.py`、`train_dpo.py`、`train_grpo.py`：迁移配置和实验入口思想。
- `reward_functions.py`、`test_rewards.py`：保留“reward 必须单测”的做法。
- `agent/agent_loop.py`、`parser.py`：作为 Phase 1 minimal runtime 的学习输入。
- `scripts/evaluate_agent.py`：保留 pass@k、tool/format 指标框架。
- `reports/experiment_log.md`、`gpu_usage_log.md`：升级为结构化 experiment manifest。

### 3.3 必须重构

- toy SFT/Preference/GRPO 数据改为版本化领域数据。
- 固定 5 个 Prompt 的输出对比改为冻结测试集和置信区间。
- 规则客户端指标与真实模型指标分开报告。
- 保存 adapter/checkpoint manifest，训练前验证依赖 artifact 存在。
- GRPO 保存原始 rollout、分项 reward、KL、clip ratio 和失败类别。
- vLLM 在 4090 上补真实 TTFT、TPS、并发、显存与 LoRA 加载结果。

### 3.4 关键失败及其价值

| 失败 | 原因 | 2.0 预防措施 |
| --- | --- | --- |
| GRPO reward 全零 | 输出不符合严格 JSON；样本/步数过少 | 先 Tool SFT、curriculum、分项 reward 监控 |
| 未从目标 SFT adapter 继续训练 | adapter 权重缺失 | artifact preflight，缺失即 fail-fast |
| `<think>` 破坏协议 | reasoning 文本混入 JSON | 使用原生 tool calling、non-thinking template 或协议解析层 |
| Agent 100% 指标失真 | 使用 RuleBasedModelClient | 报告中强制标注 client type，真实模型单独评测 |
| Serving 无实测 | 无 GPU 运行 | Phase 11 设真实性能退出门槛 |

## 4. 新旧架构映射

| 旧模块 | 2.0 目标模块 | 迁移方式 |
| --- | --- | --- |
| `ChatAgentPipeline` | `agent/graph.py` | 固定 stages 变节点，增加条件边 |
| `ChatPipelineContext` | `AgentState` | 增加 plan、observations、budget、approval、status |
| `RiskAssessment` | `safety/risk_fusion.py` | 规则 + 分类器 + threshold |
| `LexicalRetriever` | `rag/hybrid_retriever.py` | 词法 baseline + vector + reranker |
| `AgentTraceStep` | `observability/events.py` | 事件版本、allowlist、耗时、成本、审批 |
| `run_all_evals` | `evals/runner.py` | 统一 suite registry 和 artifact hash |
| Stage 07 loop | `agent/minimal_runtime.py` | 仅教学/基准，后迁移 LangGraph |
| Stage 03-05 scripts | `training/{sft,dpo,grpo}` | 配置统一、preflight、可复现 manifest |

## 5. 迁移顺序

1. 保存两个旧仓库的审计 commit/hash 和基线报告。
2. 迁移 Schema、夹具和测试，不迁移未测试运行时代码。
3. 实现最小 Agent Loop，使用旧风险规则和 Mock Retrieval。
4. 建立 LangGraph 正式 Runtime。
5. 重建 RAG、Memory、Safety 数据层。
6. 把后训练脚本适配到统一轨迹 Schema。
7. 只有在真实模型评测优于 baseline 后，才替换 Mock/固定回复。

## 6. 验收

- [ ] 每个复用模块都有原路径、新路径、迁移测试和 owner。
- [ ] `original_code/` 没有被产品包直接导入。
- [ ] 规则客户端和真实模型结果明确分离。
- [ ] 所有训练 artifact 在运行前做存在性和 hash 校验。
- [ ] 旧项目测试基线可在 2.0 评测框架复现。
