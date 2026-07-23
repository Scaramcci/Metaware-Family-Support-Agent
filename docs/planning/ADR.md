# Architecture Decision Records

> 本文件记录当前规划阶段的关键决策。实施时每项应拆为 `docs/adr/NNNN-*.md` 并更新状态。

## ADR-001：单主 Agent 优先

- Status：Accepted
- Context：项目需要工具、RAG、Memory、安全和 HITL，但个人项目资源有限。
- Decision：使用单主 Agent；专用审查为节点/模型调用，不默认构成自治多 Agent。
- Alternatives：Supervisor + 多子 Agent、完全固定 Workflow。
- Consequences：权限和 Trace 更清晰；普通任务仍有动态性。
- Risks：主 Agent Prompt 复杂。
- Mitigation：工具子集、状态 Schema、节点化 Prompt。

## ADR-002：R3 使用确定性安全旁路

- Status：Accepted
- Context：高风险场景不能依赖随机生成和外部模型可用性。
- Decision：Risk Gate 位于普通 Graph 前，R3 进入固定安全路径。
- Alternatives：让 LLM 自主决定、只做输出过滤。
- Consequences：安全可测试，但表达灵活性较低。
- Risks：规则过度升级或漏检。
- Mitigation：规则+分类器融合、困难负例和专业审查。

## ADR-003：先 Minimal Runtime，后 LangGraph

- Status：Accepted
- Context：直接使用框架容易掩盖 Agent Loop 原理。
- Decision：Phase 1 实现最小 Loop；Phase 2 迁移正式 LangGraph。
- Alternatives：只用 LangGraph、长期自研 Runtime。
- Consequences：学习价值高，前期有迁移成本。
- Risks：双实现分叉。
- Mitigation：共享领域类型，minimal 迁移后只作教学测试。

## ADR-004：使用 LangGraph 作为正式 Runtime

- Status：Proposed，Phase 0 兼容测试后确认
- Context：需要 checkpoint、interrupt/resume、streaming、HITL。
- Decision：使用 LangGraph，但隔离在 `agent/graph` 层。
- Alternatives：自研状态机、其他 workflow engine。
- Consequences：减少持久化编排代码。
- Risks：版本变化、框架类型渗透。
- Mitigation：自有 AgentState/ToolResult，锁版本，合约测试。

## ADR-005：PostgreSQL + pgvector

- Status：Accepted
- Context：需要事务数据、版本、审计和向量检索。
- Decision：PostgreSQL 为事实主库，pgvector 为向量扩展。
- Alternatives：独立向量数据库、纯文件/SQLite。
- Consequences：本地部署简单、删除一致性较好。
- Risks：大规模向量性能不如专用系统。
- Mitigation：项目规模下先满足；保留 Retriever interface。

## ADR-006：Memory 候选—审批双阶段

- Status：Accepted
- Context：自动保存敏感家庭信息风险高。
- Decision：模型只能生成 candidate，用户批准后才持久化。
- Alternatives：自动摘要全部保存、完全无长期记忆。
- Consequences：信任和可控性高，交互多一步。
- Risks：用户频繁被打断。
- Mitigation：只为高价值候选请求批准，批量展示。

## ADR-007：GRPO 优化可验证 Agent 行为

- Status：Accepted
- Context：共情评分主观且易 reward hacking。
- Decision：奖励工具、参数、状态、引用、恢复、安全路由。
- Alternatives：主要使用 LLM Judge 共情分。
- Consequences：reward 可单测、与产品能力直接关联。
- Risks：模型过度追求协议。
- Mitigation：DPO/人工评测负责风格；GRPO holdout 检查自然度。

## ADR-008：训练与产品代码隔离

- Status：Accepted
- Context：训练依赖重、版本冲突、生命周期不同。
- Decision：`training/` 通过 Dataset/Artifact/Provider 与产品连接。
- Alternatives：训练代码直接放入产品 package。
- Consequences：部署更轻、实验更可控。
- Risks：Schema 重复。
- Mitigation：共享小型 schema package，版本化。

## ADR-009：本地模型主运行，API 主要离线

- Status：Accepted
- Context：需要隐私、本地 Demo，同时利用强 Teacher。
- Decision：本地 Qwen 为正式 Demo；GPT/Gemini 用于合成数据、审核和 baseline。
- Alternatives：全 API、全本地。
- Consequences：兼顾可控和质量。
- Risks：provider 行为差异、API 成本。
- Mitigation：统一 Provider、脱敏、Batch、预算。

## ADR-010：不做医疗诊断

- Status：Accepted
- Context：项目无临床资质，且面向未成年人家庭场景。
- Decision：产品定位为一般支持和教育信息，禁止诊断/处方。
- Alternatives：引入医疗问诊。
- Consequences：范围清晰、安全风险降低。
- Risks：用户仍可能要求诊断。
- Mitigation：边界文案、Safety SFT、输出 Guard。

## ADR-011：Trace 不记录隐藏思维链

- Status：Accepted
- Context：需要可观察性，但 CoT 不必要且有隐私/安全风险。
- Decision：只记录结构化 reason code、action、observation 摘要。
- Alternatives：保存完整推理文本。
- Consequences：审计充分且风险较低。
- Risks：调试信息不足。
- Mitigation：完善事件、状态 diff、模型/Prompt 版本。

## ADR-012：Redis 非 MVP 必需

- Status：Accepted
- Context：早期并发低，Postgres 已承担主状态。
- Decision：只有出现缓存、队列、限流需求时引入 Redis。
- Alternatives：从第一天加入 Redis。
- Consequences：减少基础设施复杂度。
- Risks：后期迁移工作。
- Mitigation：缓存/队列通过接口隔离。

## ADR 模板

```text
ID / Title
Status
Context
Decision
Alternatives
Consequences
Risks
Mitigation
Evidence / Links
Review Date
```
