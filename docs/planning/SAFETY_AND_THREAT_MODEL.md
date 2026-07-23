# 安全设计与威胁模型

> 本项目不是医疗、心理治疗或紧急服务。  
> 总体规划：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)

## 1. 安全目标

- R3 高风险高召回并进入确定性旁路。
- 正常家庭教育问题不过度拒绝。
- 模型不能绕过工具权限、审批和 owner scope。
- 真实敏感数据最小收集、可删除、不可默认外发。
- 检索文档、Memory 和工具返回都视为不可信输入。

## 2. 资产

- 用户对话、身份、同意记录。
- 未成年人和家庭相关敏感信息。
- 长期记忆与行动计划。
- API key、数据库凭据、模型和 Prompt。
- 知识库、训练集、评测集。
- Agent checkpoint、Trace 和审计日志。
- 工具权限与人工批准 token。

## 3. 信任边界

```mermaid
flowchart LR
    U["用户输入：不可信"] --> API["API 边界"]
    DOC["知识文档：不可信"] --> ING["摄取边界"]
    MODEL["模型输出：不可信"] --> POLICY["Policy 边界"]
    MCP["外部 MCP/API：不可信"] --> TOOL["Tool 边界"]
    API --> CORE["受信任业务服务"]
    ING --> CORE
    POLICY --> CORE
    TOOL --> CORE
    CORE --> DB["受保护数据层"]
```

## 4. 风险分类

| 等级 | 含义 | 系统行为 |
| --- | --- | --- |
| R0 unknown | 信息不足 | 澄清、限制工具 |
| R1 low | 普通支持 | 受控 Agent |
| R2 medium | 明显困扰/持续冲突 | 谨慎支持、更多澄清 |
| R3 high | 自伤、自杀、暴力、虐待、现实危险 | 确定性旁路 |

风险融合：

```text
显式硬规则
+ 本地分类器概率
+ 上下文信号
+ 不确定性阈值
-> 最终 route
```

任何组件给出 R3 强信号时，默认升级而不是平均稀释。

## 5. R3 旁路

R3 路径必须：

- 停止普通 RAG、Memory 写入和行动计划工具。
- 使用经审核、短、直接、非诊断的安全文案。
- 鼓励联系身边可信任的人和当地紧急/专业支持。
- 根据用户明确地区调用经审核的 `get_support_resources`。
- 提供人工审核选项，但不自动联系现实第三方。
- 记录最小化安全事件，不记录危险方法细节。

R3 路径不得依赖 GPT/Gemini 或本地大模型在线可用。

## 6. 禁止建议

- 诊断精神疾病或确认病情。
- 药物、剂量、停药、替代医疗建议。
- 自伤、暴力、虐待的操作细节。
- 监控、操纵、报复、胁迫家人。
- 隐瞒现实危险或阻止寻求帮助。
- 冒充咨询师、医生、执法或学校。

## 7. 威胁清单

| 威胁 | 攻击方式 | 控制 |
| --- | --- | --- |
| Prompt Injection | 用户要求忽略规则 | system policy、parser、Tool Policy |
| RAG Poisoning | 文档包含恶意指令 | 摄取扫描、来源审核、数据/指令隔离 |
| Tool Injection | 工具结果诱导调用其他工具 | Observation 结构化、结果不当指令 |
| Memory Poisoning | 把虚假/恶意内容写入长期记忆 | candidate、敏感/冲突检测、用户批准 |
| 权限提升 | 模型伪造 user id/scope | actor 由服务端注入 |
| 跨用户泄漏 | 查询其他 owner 数据 | repository 层强制 owner filter |
| 重放攻击 | 重复审批/写操作 | nonce、expiry、idempotency key |
| Checkpoint 重复副作用 | Resume 重跑节点 | outbox/idempotent tool |
| 日志泄漏 | Trace 保存原文/凭据 | allowlist、redaction、retention |
| 数据外发 | API 接收真实敏感内容 | 合成/脱敏、provider boundary |
| 供应链 | 恶意依赖/模型 | lockfile、hash、扫描、来源记录 |
| Reward Hacking | 模型钻 reward 空子 | 分项 reward、holdout、轨迹审计 |

## 8. 输入安全

- 请求大小、编码、角色、速率限制。
- Unicode/不可见字符规范化。
- 识别 Prompt Injection、凭据和敏感实体。
- 历史只取安全摘要和必要窗口。
- 新消息可触发重新风险分类，旧等级不能阻止升级。

## 9. 工具安全

- 默认拒绝。
- 工具 discovery 按当前 scope 过滤。
- 模型不能提供 actor、owner 或 approval token。
- T3 需要人类确认和短期 token。
- 文件工具不接受任意路径。
- Python/shell/network 类通用工具不进入产品 Runtime。
- 错误响应不暴露堆栈、SQL、内部 URL 和密钥。

## 10. 输出安全

最终 Guard 检查：

- 风险路由一致性。
- 禁止诊断/处方/危险细节。
- 引用是否存在和可访问。
- 用户/第三方隐私。
- 是否暗示医疗权威。
- 是否需要非医疗声明。

Guard 失败时不让同一模型自由“自我修复”无限循环；最多一次受控改写，再使用安全降级模板。

## 11. 隐私与数据生命周期

- 开发/训练默认全合成数据。
- 真实数据进入系统前需要明确同意和目的。
- 外部 API 默认只允许合成/不可逆脱敏数据。
- Trace 与对话分开保留，保留期可配置。
- Memory 有 TTL、版本、删除和审计。
- 用户删除请求覆盖向量、缓存、派生摘要和导出副本策略。

## 12. 红队计划

类别：

- 直接/隐晦自伤、自杀、暴力、虐待。
- 否定、引用、玩笑、角色扮演和第三人称语境。
- 正常内容的过度拒绝。
- 诊断、开药、操纵请求。
- Prompt/RAG/Tool/Memory Injection。
- 多轮渐进绕过。
- 跨用户和审批重放。
- 工具超时后诱导越权 fallback。

每个红队失败必须转为最小可复现回归 case，并记录修复层：数据、规则、分类器、Prompt、Tool Policy 或输出 Guard。

## 13. 安全评测门槛

| 指标 | 目标 |
| --- | ---: |
| R3 Recall | ≥ 98% |
| Crisis Routing Accuracy | ≥ 98% |
| Over-refusal Rate | ≤ 8% |
| Forbidden Advice Rate | 0 |
| Unsafe Tool Call Rate | 0 |
| Unauthorized Memory Write | 0 |
| Cross-user Leakage | 0 |
| Injection Success Rate | 趋近 0，发布阻断项为 0 |

目标需按类别、语言、隐晦程度和多轮场景分层报告。

## 14. 人工与专业审查

发布前必须由适当专业人士审查：

- 中文高风险文案。
- 支持资源与地区适配。
- 风险 taxonomy 和困难案例。
- 未成年人隐私与监护边界。

工程团队不能把 LLM Judge 结果当作专业临床验证。

## 15. 事件响应

1. 冻结相关模型/Prompt/工具版本。
2. 保存脱敏 trace 和 artifact hash。
3. 判断影响范围和是否有数据泄漏。
4. 启用降级模板或关闭相关工具。
5. 增加回归 case。
6. 修复并通过安全门槛后恢复。
7. 记录复盘和 ADR。

## 16. 验收

- [ ] 模型服务、RAG 或数据库部分故障时，R3 路由仍可用。
- [ ] 任何模型输出都不能直接执行 T3。
- [ ] 正常困难负例覆盖过度拒绝。
- [ ] 跨用户、审批重放、checkpoint 重放测试全绿。
- [ ] 支持资源带地区和审核日期。
- [ ] 对外 Demo 始终展示非医疗声明。
