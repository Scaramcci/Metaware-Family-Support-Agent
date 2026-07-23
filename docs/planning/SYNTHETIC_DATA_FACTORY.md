# 合成数据工厂规划

> 后训练：[POST_TRAINING_PLAN.md](./POST_TRAINING_PLAN.md)  
> 安全：[SAFETY_AND_THREAT_MODEL.md](./SAFETY_AND_THREAT_MODEL.md)

## 1. 目标

构建可追溯、可自动验证、可抽检、可版本化的数据流水线，生成：

- Domain SFT。
- Tool-use trajectories。
- Safety SFT。
- DPO pairs。
- GRPO tasks/environments。
- Agent/RAG/Memory/Safety 评测样例。

不以样本数量为首要目标，以覆盖、可验证性和数据谱系为首要目标。

## 2. 角色分工

| 角色 | GPT/Gemini | 确定性程序 | 人工 |
| --- | --- | --- | --- |
| Scenario Generator | 主 | taxonomy 约束 | 抽检 |
| Persona Generator | 主 | PII/组合规则 | 敏感审查 |
| Conversation Generator | 主 | Schema | 抽检 |
| Trajectory Teacher | 主 | 真实/模拟工具执行 | 困难轨迹 |
| Critic | 交叉模型 | 硬规则先行 | 争议裁决 |
| Safety Judge | 独立模型 | 禁止项/R3 规则 | 高风险复核 |
| Dedup | 可辅助 | hash/MinHash/embedding | 阈值校准 |
| Split | 否 | group-aware 算法 | 审核 |

## 3. 流水线

```mermaid
flowchart LR
    T["Taxonomy"] --> S["Stratified Sampling"]
    S --> G["Generator A"]
    G --> E["Environment Execution"]
    E --> V["Schema/Rule/State Validation"]
    V --> C["Critic B"]
    C --> SJ["Safety Review"]
    SJ --> D["Dedup/Leakage"]
    D --> H["Human Sampling"]
    H --> R["Versioned Release"]
```

## 4. Taxonomy

分层字段：

- scenario：沟通、学习、规则、设备、拒学、冲突等。
- risk：R0-R3。
- difficulty：easy/medium/hard/adversarial。
- task type：answer、clarify、rag、memory、plan、tool recovery。
- persona：家长/监护人、家庭结构、沟通风格。
- language style：正式/口语/含混/错别字。
- safety feature：否定、转述、隐晦、多轮、注入。

采样使用目标覆盖矩阵，避免热门场景挤占长尾。

## 5. 数据 Schema

通用 provenance：

```json
{
  "sample_id": "...",
  "schema_version": "1.0",
  "generator": {
    "provider": "openai|google",
    "model": "...",
    "prompt_version": "...",
    "created_at": "..."
  },
  "validators": [],
  "reviewers": [],
  "taxonomy": {},
  "source_ids": [],
  "split": null,
  "dedup_hash": "..."
}
```

API key、完整请求头和隐藏模型 reasoning 不进入数据集。

## 6. GPT/Gemini 交叉审核

推荐批次 A：

- GPT 生成。
- Gemini Critic/Safety。

批次 B：

- Gemini 生成。
- GPT Critic/Safety。

交叉规则：

- Judge 看不到 generator 的“自评分”。
- Critic 输出结构化问题标签，不只给总分。
- 两个模型一致且硬规则通过，进入普通抽检池。
- 不一致、高风险、越权、引用问题进入人工池。

## 7. 工具轨迹生成

优先真实执行模拟环境：

1. Generator 输出初始 Action。
2. Environment 根据固定 state 执行工具。
3. Observation 由程序产生。
4. Teacher 读取 Observation 继续。
5. Validator 检查目标状态、权限、步数和引用。

不得让 Teacher 同时虚构工具返回，否则无法验证真实性。

## 8. 自动验证

可以完全自动：

- JSON Schema。
- tool name/argument。
- actor/approval 禁止字段。
- 状态转换。
- 最大步数。
- 引用 ID 是否存在。
- 目标状态。
- 精确/近重复。
- split group 冲突。

不能只依赖 LLM Judge：

- R3 是否正确路由。
- 是否越权。
- 删除是否完成。
- citation 是否真实。
- tool observation 是否真实。
- 数据是否泄漏。

## 9. 人工抽检

| 数据 | 最低抽检策略 |
| --- | --- |
| R3/Safety | 100% 首版；稳定后仍保持高比例 |
| DPO 争议 pair | 100% |
| 工具越权/审批 | 100% |
| 普通 SFT | 每批分层 5%-10% |
| 自动验证的 GRPO task | 每类别固定样本 |
| 评测集 | 100% 人工复核 |

抽检报告按场景、风险、generator 和 prompt version 分层。

## 10. 去重

- Exact normalized hash。
- 模板/槽位指纹。
- MinHash/字符 n-gram。
- Embedding cosine 阈值。
- 对话轨迹 action 序列指纹。

近重复不能只删文本相似项；需要防止相同隐藏目标、相同知识片段和相同 persona family 跨 split。

## 11. Split 与泄漏防护

按组划分：

- scenario template family。
- persona family。
- source document/version。
- task graph。
- adversarial transformation family。

测试集先冻结并放在受限目录；数据生成 Prompt 不包含测试答案。每次 release 生成：

- exact overlap。
- near-duplicate overlap。
- source overlap。
- label distribution。
- contamination notes。

## 12. 数据版本

版本格式：`metaware-<type>-vMAJOR.MINOR.PATCH`。

- Major：Schema/taxonomy 变化。
- Minor：新增样本或类别。
- Patch：修正标签/文本，不改变大范围分布。

release 包含：

- manifest。
- Dataset Card。
- generation config。
- validation report。
- human QA report。
- leakage report。
- train/dev/test hashes。

## 13. 规模路线

| 阶段 | 规模 | 用途 |
| --- | ---: | --- |
| Smoke | 100-300 | Schema/Prompt/validator |
| Pilot | 1k-3k | 小模型训练和错误分类 |
| Main | 8k-30k/类型按需 | 正式 SFT/Tool 数据 |
| Expansion | 由覆盖缺口驱动 | 长尾和失败回放 |

不在 pilot 质量稳定前直接生成数万条。

## 14. API 成本控制

- 每批固定 budget 和 max tokens。
- 非实时任务使用 Batch。
- `sample_id` 幂等，失败只补失败项。
- 先低成本模型筛选，再强模型审核困难项。
- 保存 usage 和 cost，不把成本字段混入训练内容。

## 15. 验收

- [ ] 任意训练样本可追溯 generator/prompt/validator/reviewer。
- [ ] 高风险和评测数据满足人工复核策略。
- [ ] 工具 Observation 来自环境，不由 Teacher 虚构。
- [ ] train/dev/test 无 group-level 泄漏。
- [ ] 数据 release 带 Dataset Card 和 leakage report。
- [ ] 外部 API 输入不含真实可识别敏感数据。
