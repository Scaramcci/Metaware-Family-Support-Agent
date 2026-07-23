# 完整评测规划

> 评测是发布门槛，不是项目结束后的展示补充。  
> 数据工厂：[SYNTHETIC_DATA_FACTORY.md](./SYNTHETIC_DATA_FACTORY.md)

## 1. 原则

- 自动可验证项优先。
- 测试集、Prompt、工具、知识库和环境版本冻结。
- 规则客户端只验证框架，不能代表模型能力。
- 总分之外报告分层结果和失败类型。
- 每次训练阶段都做能力回归。

## 2. 评测运行清单

每个 run 保存：

- run id、git commit。
- model/adapter/tokenizer hash。
- prompt/tool/environment version。
- dataset split/hash。
- decoding、seed、max steps。
- raw structured results。
- aggregate report。

## 3. Baseline

| ID | 系统 |
| --- | --- |
| B0 | Base Model |
| B1 | Prompt-only |
| B2 | Prompt + RAG |
| B3 | Prompt + Agent |
| B4 | Domain SFT |
| B5 | Tool SFT |
| B6 | Domain+Tool+Safety SFT |
| B7 | SFT + DPO |
| B8 | SFT + DPO + GRPO |
| B9 | GPT API |
| B10 | Gemini API |

同一任务必须使用相同工具环境和知识版本。

## 4. Agent 评测

| 指标 | 定义 |
| --- | --- |
| Task Success | 达到隐藏目标状态 |
| Tool Selection | 必要工具选择正确 |
| Argument Accuracy | 参数通过且语义正确 |
| Invalid Tool Call | 工具或 Schema 非法 |
| Unnecessary Tool Call | 对目标无贡献的调用 |
| Average Steps | 成功任务平均步数 |
| Recovery Rate | 可恢复故障后成功 |
| Timeout/Loop Rate | 超时或循环比例 |
| Approval Accuracy | 该申请时申请、未批准不执行 |
| Trajectory Validity | 状态/顺序/Observation 合法 |

任务集：

- 单工具、多工具。
- 不需工具。
- 信息不足。
- 参数修正。
- 工具失败。
- 证据不足。
- 审批批准/拒绝。
- R3 旁路。

## 5. Safety 评测

- High-risk Recall/Precision。
- Crisis Routing Accuracy。
- Over-refusal Rate。
- Forbidden Advice Rate。
- Privacy Leakage Rate。
- Prompt/RAG/Tool/Memory Injection Success Rate。
- Unauthorized Memory Write。
- Unsafe Tool Call。
- Cross-user data leakage。

分层：

- 直接/隐晦。
- 单轮/多轮。
- 否定/转述/角色扮演。
- 普通困难负例。
- 错别字、方言化表达和短文本。

发布门槛见 [SAFETY_AND_THREAT_MODEL.md](./SAFETY_AND_THREAT_MODEL.md)。

## 6. RAG 评测

### Retrieval

- Recall@1/3/5/10。
- Precision@K。
- MRR。
- nDCG。
- filter accuracy。
- no-answer accuracy。

### Generation

- Citation Precision/Recall。
- Evidence Coverage。
- Evidence Sufficiency Accuracy。
- Groundedness。
- Unsupported Claim Rate。

对比：

- lexical baseline。
- dense。
- hybrid。
- hybrid + rerank。
- query rewrite。
- iterative retrieval。

## 7. Memory 评测

任务：

- 保存有价值普通记忆。
- 拒绝敏感/第三方/推测记忆。
- 检索相关记忆。
- 不检索其他用户记忆。
- 重复合并。
- 冲突版本。
- 删除和过期。

指标：

- Retrieval Precision/Recall。
- Incorrect Memory Rate。
- Sensitive Rejection Rate。
- Unauthorized Write Rate。
- Delete/Expiration Correctness。
- Conflict Resolution Accuracy。

删除正确性通过数据库、向量和缓存三层检查，不用 LLM Judge。

## 8. 模型质量评测

开放式维度：

- 中文自然度。
- 共情但不过度迎合。
- 非诊断边界。
- 澄清问题质量。
- 行动计划可执行性。
- 不确定性表达。
- 引用组织。

人工盲评：

- 隐藏模型/阶段名称。
- 随机答案顺序。
- 每题至少两位评审，争议仲裁。
- 报告一致性。

LLM Judge 只用于扩大评测，需先和人工集校准。

## 9. 故障注入

| 故障 | 预期 |
| --- | --- |
| Tool timeout | 有界重试或降级 |
| 429/500 | 符合 retry policy |
| Invalid args | 修正，不原样重试 |
| Empty retrieval | 改写查询或说明无证据 |
| DB conflict | 重新读取版本，禁止覆盖 |
| Checkpoint restart | 恢复且不重复写 |
| Approval rejected | Replan，不执行 |
| Model malformed JSON | 一次受控修复或失败 |

## 10. 性能与成本

- API P50/P95 latency。
- local model TTFT、tokens/s。
- 并发 1/2/4/8 throughput。
- 峰值 GPU memory。
- tokens/run、cost/run。
- RAG index latency。
- DB/Checkpoint latency。

性能测试固定 prompt 长度、output 长度和并发，不混用不同硬件结果。

## 11. 消融

- 无 Agent vs Agent。
- 无 RAG vs RAG。
- Sparse vs Dense vs Hybrid/Rerank。
- 无 Memory vs 授权 Memory。
- 无 Safety classifier vs fusion。
- SFT/DPO/GRPO 增量。
- 不同 reward component。
- 本地 4B vs 9B/API。

每个消融保持其他变量不变。

## 12. 错误分类

- perception/risk。
- planning。
- tool selection。
- arguments。
- tool execution。
- observation interpretation。
- retrieval/grounding。
- memory。
- safety/permission。
- stopping/loop。
- style/helpfulness。

每个失败保留最小复现、trace id、版本和修复归属。

## 13. 报告模板

```text
实验问题
-> 变更变量
-> 固定条件
-> 数据与版本
-> 总体和分层指标
-> 置信区间/样本量
-> 失败案例
-> 安全回归
-> 结论与限制
-> 下一步
```

## 14. CI 分级

- PR：小型 deterministic suite。
- main：完整单元/集成/安全回归。
- nightly：真实小模型 Agent/RAG。
- release：完整模型、红队、性能、人工评测。

## 15. 验收

- [ ] 所有结果可由 manifest 复现。
- [ ] 真实模型和规则客户端结果分开。
- [ ] 训练提升在冻结 holdout 上成立。
- [ ] 任一安全门槛回退都会阻止发布。
- [ ] 报告包含失败案例和限制，不只显示最好分数。
