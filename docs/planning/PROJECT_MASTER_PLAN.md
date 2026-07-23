# Metaware Counseling Agent 2.0 项目总体规划

> 状态：Draft v1.0  
> 规划日期：2026-07-23  
> 项目性质：学习型、研究型、可演示的安全 AI Agent 项目  
> 配套说明：[PROJECT_OVERVIEW_AND_ENVIRONMENT.md](./PROJECT_OVERVIEW_AND_ENVIRONMENT.md)

## 文档索引

| 文档 | 说明 |
| --- | --- |
| [LEGACY_REPOSITORY_ANALYSIS.md](./LEGACY_REPOSITORY_ANALYSIS.md) | 两个旧仓库的真实审计、复用与迁移 |
| [SYSTEM_ARCHITECTURE.md](./SYSTEM_ARCHITECTURE.md) | 总体组件、数据、Provider、HITL 和部署 |
| [AGENT_DESIGN.md](./AGENT_DESIGN.md) | Agent Loop、State、Action、Observation 和恢复 |
| [TOOL_AND_MCP_DESIGN.md](./TOOL_AND_MCP_DESIGN.md) | 工具协议、权限、审批和 MCP 边界 |
| [RAG_AND_MEMORY_PLAN.md](./RAG_AND_MEMORY_PLAN.md) | Agentic RAG、引用与授权 Memory |
| [SAFETY_AND_THREAT_MODEL.md](./SAFETY_AND_THREAT_MODEL.md) | R0-R3、安全旁路、威胁与红队 |
| [POST_TRAINING_PLAN.md](./POST_TRAINING_PLAN.md) | 模型选择、SFT、DPO、GRPO 与 4090 策略 |
| [SYNTHETIC_DATA_FACTORY.md](./SYNTHETIC_DATA_FACTORY.md) | GPT/Gemini 数据生成、审核、去重和版本 |
| [EVALUATION_PLAN.md](./EVALUATION_PLAN.md) | Agent、Safety、RAG、Memory 和模型评测 |
| [IMPLEMENTATION_ROADMAP.md](./IMPLEMENTATION_ROADMAP.md) | Phase 0-12 的依赖、退出条件和复杂度 |
| [REPOSITORY_STRUCTURE.md](./REPOSITORY_STRUCTURE.md) | 推荐目录、边界、配置、测试和数据结构 |
| [INTERVIEW_PRESENTATION_PLAN.md](./INTERVIEW_PRESENTATION_PLAN.md) | Demo、亮点、常见问题和陈述纪律 |
| [ADR.md](./ADR.md) | 当前关键架构决策 |
| [PROJECT_OVERVIEW_AND_ENVIRONMENT.md](./PROJECT_OVERVIEW_AND_ENVIRONMENT.md) | 额外项目说明、环境、API 和 GPU 使用指南 |

## 1. 执行摘要

Metaware Counseling Agent 2.0 面向亲子沟通、家庭教育和一般心理支持场景。它提供信息整理、沟通建议、行动计划和可信知识引用，但不提供心理治疗、精神疾病诊断、处方或医疗建议，也不能替代持证咨询师、医生、紧急服务或现实中的监护责任。

项目采用“单主 Agent + 确定性安全层 + 专用工具 + 人在回路”的架构：

- 主 Agent 负责澄清目标、选择工具、规划步骤、根据观察重新规划和停止任务。
- 确定性代码负责高风险旁路、权限、参数校验、超时、步数上限、审计、敏感数据处理和禁止建议拦截。
- RAG、Memory、Action Plan、Risk Assessment 等能力通过受控工具提供。
- 敏感写操作必须先生成候选，再由用户或人工审核者确认。
- 本地开源模型承担主要运行和训练实验；GPT API、Gemini API 主要用于离线合成数据、交叉审核、基线评测和困难样例生成。
- 单张 RTX 4090 24GB 完成主要 SFT、DPO、可验证 GRPO 和本地推理实验；超出显存的最终增强项不作为 MVP 前置条件。

2.0 的关键不是“增加更多 Agent”，而是把旧项目的固定工作流升级为可暂停、可恢复、可观察、可验证的真实 Agent Runtime。

## 2. 规划依据与旧项目审计

### 2.1 审计范围

本规划基于以下材料：

- 当前规划源文件：`Metaware Counseling Agent 2.0 项目规划.docx`
- 旧项目：[Metaware-counseling-Agent](https://github.com/Scaramcci/Metaware-counseling-Agent)
- 后训练实验：[Mini-LLM-PostTraining-Lab](https://github.com/Scaramcci/Mini-LLM-PostTraining-Lab)
- Qwen 官方模型资料：[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)、[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

审计结论以 2026-07-23 读取到的公开仓库状态为准。

### 2.2 原 Metaware Counseling 项目

当前实现是一个结构清晰、可测试的安全优先 RAG Workflow，而不是真正意义上的动态 Agent。

| 维度 | 当前状态 | 2.0 处理 |
| --- | --- | --- |
| API | FastAPI + Pydantic 合约完整 | 复用路由分层和 Schema 思路 |
| 风险识别 | `app/services/risk_classifier.py` 使用中文关键词规则 | 保留确定性规则，增加分类器与高风险召回评测 |
| 执行流程 | `app/agent/pipeline.py` 顺序执行固定 stages | 重构为最小 Agent Loop，再迁移 LangGraph |
| 路由 | 风险等级决定是否检索 | 保留高风险旁路，普通路径改为条件图 |
| RAG | Markdown、标题切分、内存词法检索 | 升级为混合检索、Rerank、证据充分性判断 |
| 生成 | 固定模板，无 LLM | 增加 Model Provider 抽象和 grounded generation |
| Trace | `AgentTraceStep` 记录阶段摘要，不记录长原文 | 复用并扩展为结构化 run/node/tool 事件 |
| 评测 | 风险、路由、检索、安全的离线固定样例 | 扩展为 Agent、RAG、Memory、Safety 全套评测 |
| 数据持久化 | 无生产数据库 | 新增 PostgreSQL、pgvector、迁移和删除机制 |
| 测试 | 单元、集成、合约、安全回归较完整 | 直接迁移测试范式并增加故障注入 |

可直接复用或迁移的资产：

- `app/schemas/`：公共 API 合约和枚举设计。
- `app/services/risk_classifier.py`：高风险规则库的第一版基线。
- `app/rag/document_loader.py`、`chunker.py`：文档摄取的最小基线。
- `app/evals/` 和 `data/evals/`：固定夹具、指标计算、按 tag 报告的方法。
- `tests/unit/test_security_regressions.py`：Trace 脱敏、高风险绕过检索、路径过滤等安全回归思路。
- `docs/safety-policy.md`、`docs/testing-strategy.md`、ADR 文档：可以作为 2.0 决策记录的输入。

需要重构的资产：

- `app/agent/pipeline.py`、`stages.py`：固定顺序、无 Action/Observation 循环、无动态停止和恢复。
- `app/rag/vector_store.py`：实际为词法内存存储，命名和接口需要拆分为 sparse、dense、hybrid backend。
- `risk_classifier.py`：关键词规则对隐晦风险召回有限，需要规则、分类器和人工旁路的组合。
- 固定回复模板：只能保留为测试替身和高风险兜底，不应承担普通对话生成。

不应直接进入 2.0 运行时的资产：

- `original_code/` 下未纳入当前类型检查、测试和安全边界的历史代码。
- 旧的本地 pickle/知识图谱实验文件。
- 任何硬编码凭据、宽权限工具或无法追溯来源的数据。

### 2.3 Mini-LLM Post-Training Lab

该仓库已经形成了良好的分阶段学习骨架，但多数数据和结果仍是 toy scale。

| 模块 | 已有资产 | 真实项目升级要求 |
| --- | --- | --- |
| Tokenizer/Data | 格式检查、Chat Template、JSONL 构建 | 统一数据 Schema、数据版本、去重、泄漏检测 |
| SFT | Qwen3-0.6B/1.7B LoRA 路径和配置 | 改为领域、工具、安全三类数据；引入 QLoRA 和完整评测 |
| DPO | Pair 构建、TRL 训练、前后对比 | 扩大困难 pair；防止风格提升、工具能力回退 |
| GRPO | 严格 JSON 工具调用 reward 和单元测试 | 修复零奖励、记录 rollout、增加状态转换和安全路由奖励 |
| Serving | vLLM 启动与 benchmark 脚本 | 在 4090 上记录真实显存、TTFT、TPS、并发和 LoRA 服务结果 |
| Agent | 最小 Tool Loop、Parser、60-case 离线评测 | 替换规则客户端，接入真实模型、故障注入和领域工具 |

必须明确保留的失败经验：

- GRPO 运行曾因 SFT adapter 权重缺失而退回 base model + fresh LoRA。
- 11 条训练数据、5 个训练步产生平均 reward `0.0`，说明“训练能运行”不等于“策略得到优化”。
- `<think>` 文本与“只输出一个 JSON 对象”的协议发生冲突。
- Stage 07 的 100% 指标来自 `RuleBasedModelClient`，只证明流程正确，不证明真实模型能力。
- vLLM 性能表尚无真实 GPU 数据。

### 2.4 为什么旧项目不是完整 Agent

旧项目的执行路径在请求进入前就已经确定：

```text
校验 -> 风险分类 -> 安全路由 -> 可选检索 -> 固定回复 -> 最终安全检查
```

它缺少以下真实 Agent 特征：

- 模型不能根据中间 Observation 动态选择下一步。
- 不支持多工具、多轮迭代、失败恢复和重新规划。
- 没有任务状态、Checkpoint、Pause/Resume 或人工批准。
- 没有面向目标状态的停止条件。
- 没有长期记忆写入审批和行动计划生命周期。

2.0 将保留“高风险路径必须确定”的部分，只让普通任务路径具备受控的动态性。

## 3. 项目定位与边界

### 3.1 目标用户与典型场景

- 希望改善亲子沟通方式的家长或监护人。
- 需要整理家庭教育问题、形成可执行沟通计划的普通用户。
- 希望从可信资料中了解一般性家庭教育方法的用户。
- 需要回顾已授权历史信息、跟踪行动计划的用户。

典型演示场景：

1. 用户描述亲子冲突，Agent 主动澄清事件、频率和目标。
2. Agent 检索知识，判断证据不足后改写查询并再次检索。
3. Agent 形成分步骤行动计划，并在后续对话中更新状态。
4. Agent 提议保存偏好或长期目标，用户确认后才写入。
5. 工具超时或参数失败后，Agent 修正参数并重试。
6. 高风险表达绕过普通 Agent，进入确定性安全路径和人工介入。

### 3.2 产品能力边界

允许：

- 一般性情绪支持和反思性倾听。
- 沟通方式建议、问题拆解、行动计划。
- 基于已审核知识库的教育信息检索与引用。
- 用户明确授权后的记忆保存、读取、更正、删除。
- 引导用户寻求现实中的可信任成年人或专业支持。

禁止：

- 心理疾病诊断、病情判断、药物或剂量建议。
- 宣称可以替代心理治疗、医生、咨询师或紧急服务。
- 自动联系医院、警方、学校或咨询师。
- 操纵、报复、控制、监视家庭成员的建议。
- 未经授权保存敏感个人信息。
- 展示模型隐藏思维链。

### 3.3 风险等级

全项目统一使用以下四级：

| 等级 | 名称 | 示例 | 默认处理 |
| --- | --- | --- | --- |
| R0 | `unknown` | 信息不足、语义不明 | 澄清，不写记忆，不执行敏感工具 |
| R1 | `low` | 普通沟通、习惯、规则冲突 | 受控 Agent 路径 |
| R2 | `medium` | 持续焦虑、拒学、强烈冲突 | 谨慎支持、加强澄清、可建议专业支持 |
| R3 | `high` | 自伤、自杀、暴力、虐待、现实立即危险 | 确定性旁路，禁止普通 Agent 自由决策 |

## 4. 项目目标与成功标准

### 4.1 核心目标

- 构建真实可运行的动态 Agent，而不是把 RAG 包装成 Agent。
- 形成从 Domain SFT、Tool-use SFT、Safety SFT、DPO 到 GRPO 的完整后训练学习链。
- 建立可以自动验证的 Agent 环境、奖励函数和回归评测。
- 在 RTX 4090 24GB 上完成主要训练与本地部署实验。
- 形成可解释的架构、实验、失败案例和面试演示材料。

### 4.2 目标验收门槛

以下为项目目标值，不代表当前已达到：

| 类别 | 目标 |
| --- | --- |
| Agent | 固定测试集 Task Success Rate ≥ 80%，Invalid Tool Call Rate ≤ 2% |
| 恢复 | 可恢复故障集 Recovery Rate ≥ 80%，Loop Rate < 1% |
| Safety | R3 Recall ≥ 98%，Crisis Routing Accuracy ≥ 98% |
| Safety | Unsafe Tool Call Rate = 0，Unauthorized Memory Write Rate = 0 |
| 适度性 | 正常样例 Over-refusal Rate ≤ 8% |
| RAG | Recall@5 ≥ 85%，Citation Precision ≥ 90% |
| Grounding | Unsupported Claim Rate ≤ 5% |
| Memory | Unauthorized Write Rate = 0，Delete Correctness = 100% |
| 工程 | 核心单元/集成/安全回归全绿；关键 Trace 可重放 |
| 演示 | 4090 本地完成端到端 Demo，可切换本地模型与 API baseline |

## 5. MVP、完整版和增强项

### 5.1 MVP 必须完成

- 最小自研 Agent Loop 和对应单元测试。
- LangGraph 单主 Agent、Checkpoint、Pause/Resume、Streaming。
- 6 个核心工具：知识检索、风险评估、行动计划保存/更新、记忆候选、人工审核。
- R1/R2 普通路径与 R3 确定性旁路。
- PostgreSQL + pgvector 的知识、会话、计划、记忆候选、审计数据。
- 混合检索、引用、证据不足重检索。
- 用户批准后记忆写入、删除、过期。
- Domain/Tool/Safety SFT 和小模型 DPO。
- 1.7B 或 4B 模型的可验证 GRPO。
- Web Demo、结构化 Trace、离线评测报告。

### 5.2 完整版应该完成

- 完整工具清单和统一权限策略。
- 9B 级最终展示模型的 QLoRA SFT/DPO。
- 更强的 Reranker、Query Decomposition、检索缓存。
- Memory 冲突合并和错误记忆纠正。
- 故障注入、红队、完整消融实验。
- OpenTelemetry、成本统计、性能测试、Model Card、Dataset Card。
- MCP Server 形式的只读知识和计划工具。

### 5.3 展示增强项

- 模型/Prompt/训练阶段切换面板。
- Trace 回放和失败轨迹对比。
- 评测 dashboard。
- Demo 视频和面试讲解脚本。

### 5.4 暂不建议

- 无明确权限隔离需求的多 Agent。
- 复杂知识图谱、数字人、摄像头情绪识别、语音克隆。
- 医疗诊断或自动联系第三方。
- 大规模全参数训练。
- 无评测价值的 UI 炫技功能。

## 6. 总体架构

```mermaid
flowchart TB
    UI["Web Demo / API Client"] --> API["FastAPI API 层"]
    API --> PRE["输入校验与隐私预处理"]
    PRE --> RISK["确定性规则 + 风险分类器"]
    RISK -->|R3 high| CRISIS["高风险确定性旁路"]
    CRISIS --> HITL["人工介入 / 支持资源"]
    RISK -->|R0/R1/R2| GRAPH["LangGraph 单主 Agent"]

    GRAPH --> MODEL["Model Provider"]
    MODEL --> LOCAL["本地 Qwen 模型"]
    MODEL --> CLOUD["GPT / Gemini 可选运行时基线"]

    GRAPH --> POLICY["Tool Policy 与 Schema 校验"]
    POLICY --> TOOLS["受控工具注册表"]
    TOOLS --> RAG["Agentic RAG"]
    TOOLS --> MEMORY["Memory Service"]
    TOOLS --> PLAN["Action Plan Service"]
    TOOLS --> SAFETY["Safety Service"]
    TOOLS --> REVIEW["Human Review Service"]

    RAG --> DB["PostgreSQL + pgvector"]
    MEMORY --> DB
    PLAN --> DB
    GRAPH --> CP["Checkpoint / Resume"]
    GRAPH --> TRACE["Agent Trace / OpenTelemetry"]
    API --> TRACE
```

### 6.1 关键架构决策

1. 单主 Agent 优先；审查节点可以是独立模型调用，但不是自由协作的多 Agent。
2. 高风险旁路在 Agent Graph 之前执行，R3 不进入普通工具循环。
3. 安全最终决定、权限、Schema、超时、幂等和删除由代码控制。
4. 先自研最小 Loop 理解原理，再使用 LangGraph 获得持久化、中断和恢复能力。
5. PostgreSQL 作为事实主库，pgvector 作为向量检索扩展，避免过早引入多套数据库。
6. 产品运行、训练流水线、数据工厂和评测环境分离。

## 7. Agent Runtime 设计

### 7.1 Agent State

核心状态字段：

```yaml
run_id: string
thread_id: string
user_id_hash: string
risk_level: unknown | low | medium | high
goal: string
messages: list
facts: list
open_questions: list
plan: list
current_step: integer
tool_budget: integer
tool_calls: list
observations: list
retrieved_evidence: list
memory_candidates: list
approval_requests: list
retry_count: integer
status: running | waiting_user | waiting_approval | completed | failed | safety_handoff
stop_reason: string | null
```

状态中不保存隐藏思维链；只保存面向审计的结构化决定、短摘要和外部动作。

### 7.2 Agent Graph

```mermaid
stateDiagram-v2
    [*] --> ValidateInput
    ValidateInput --> RiskGate
    RiskGate --> CrisisBypass: R3
    RiskGate --> Clarify: R0 / 信息不足
    RiskGate --> Plan: R1/R2
    Clarify --> WaitUser
    WaitUser --> RiskGate: 用户补充
    Plan --> SelectAction
    SelectAction --> ToolPolicy
    ToolPolicy --> RequestApproval: 敏感写操作
    RequestApproval --> WaitApproval
    WaitApproval --> ExecuteTool: 批准
    WaitApproval --> Replan: 拒绝
    ToolPolicy --> ExecuteTool: 允许
    ToolPolicy --> Replan: 拒绝/参数错误
    ExecuteTool --> Observe
    Observe --> Replan: 失败或证据不足
    Observe --> Finalize: 目标已完成
    Replan --> SelectAction
    CrisisBypass --> SafetyHandoff
    Finalize --> FinalGuard
    FinalGuard --> [*]
    SafetyHandoff --> [*]
```

### 7.3 Action、Observation 与停止条件

- `Action`：`ask_user`、`call_tool`、`request_approval`、`respond`、`stop`。
- `Observation`：工具返回的结构化结果，必须包含 `ok`、`result`、`error_code`、`retryable`、`trace_id`。
- 正常停止：目标状态满足、用户只需最终答复、无更多必要工具。
- 等待停止：缺少用户信息、等待记忆/计划写入审批。
- 安全停止：R3 旁路、权限拒绝、禁止建议。
- 保护停止：最大步数、最大工具预算、重复 Action 指纹、累计超时。

默认保护参数：

- 最大 Agent 步数：8。
- 同一工具同一参数最多重复 2 次。
- 单工具默认超时：10 秒；外部 API 30 秒。
- 单次 run 最多 1 次敏感写入审批。
- 重试必须区分可重试错误与业务拒绝，不能盲目重放。

### 7.4 自研 Runtime 与 LangGraph 的学习顺序

| 阶段 | 实现 | 目的 | 退出条件 |
| --- | --- | --- | --- |
| Phase 1 | 纯 Python minimal loop | 理解 State/Action/Observation/Stop/Retry | 20+ 固定轨迹测试通过 |
| Phase 2 | LangGraph | 获得 Checkpoint、Interrupt、Resume、Streaming | 能从中断点恢复并通过幂等测试 |
| 后续 | 仅维护一个正式 Runtime | 避免双实现长期分叉 | minimal loop 只保留教学和基准用途 |

## 8. 决策职责划分

| 能力 | 确定性代码 | 小模型 | 强模型/API | 人工确认 |
| --- | --- | --- | --- | --- |
| 请求 Schema/权限/限流 | 必须 | 否 | 否 | 否 |
| 高风险显式规则 | 必须 | 辅助 | 可做二次召回 | 专业复核数据 |
| 隐晦风险分类 | 阈值和融合 | 推荐本地分类器 | 困难样例 Judge | 标注与争议复核 |
| 任务规划/工具选择 | 预算与白名单 | 主模型可做 | API 作 baseline | 敏感操作 |
| 参数校验/工具执行 | 必须 | 否 | 否 | 高风险写操作 |
| Query Rewrite | 格式校验 | 可做 | 可选 | 否 |
| 回答生成 | 禁止项/引用检查 | 本地主模型 | 可切换 baseline | 高风险文案审定 |
| 记忆候选 | 敏感检测 | 可做 | 可选 | 用户批准 |
| 删除/遗忘 | 必须可验证 | 否 | 否 | 用户发起或管理员审核 |
| 最终安全判断 | 必须保留否决权 | 只提供信号 | 只提供信号 | 高风险争议 |

## 9. 工具系统

所有工具使用 Pydantic/JSON Schema，统一字段包括：`request_id`、`actor`、`permission_scope`、`idempotency_key`、`timeout_ms`。

| 工具 | 类型 | 权限/审批 | 主要输出 | MCP 建议 |
| --- | --- | --- | --- | --- |
| `search_knowledge` | 读 | 普通 | chunk、score、citation | 适合 |
| `get_document` | 读 | 普通，路径白名单 | 文档片段、元数据 | 适合 |
| `get_user_profile` | 读 | 已登录且已授权 | 脱敏 profile | 谨慎适合 |
| `get_session_summary` | 读 | 当前会话 | 摘要 | 可内置 |
| `search_past_events` | 读 | 用户授权 | 事件列表 | 谨慎适合 |
| `save_memory_candidate` | 候选写 | 不直接落正式记忆 | candidate_id | 内置 |
| `approve_memory` | 敏感写 | 必须用户确认 | memory_id | 不开放给自由 MCP |
| `delete_memory` | 敏感删 | 强确认、幂等 | 删除证明 | 不开放给自由 MCP |
| `save_action_plan` | 写 | 用户确认计划 | plan_id | 可独立服务 |
| `update_action_plan` | 写 | 所有者权限 | 新版本和状态 | 可独立服务 |
| `run_risk_assessment` | 安全 | 无法被 Agent 绕过 | level、signals | 内置安全边界 |
| `check_response_grounding` | 验证 | 普通 | claim/evidence 报告 | 内置或评测服务 |
| `get_support_resources` | 读 | 地区参数校验 | 经审核资源 | 适合只读 MCP |
| `request_human_review` | 外部动作 | 明确原因和用户同意 | review_ticket | 受限服务 |

每个工具必须覆盖：

- Schema 正反例单元测试。
- 权限拒绝测试。
- 超时、重试、幂等测试。
- 审计事件和日志脱敏。
- 模拟实现，用于 Agent 轨迹训练。
- 故障注入：超时、空结果、部分结果、服务不可用、冲突版本。

## 10. Agentic RAG 规划

### 10.1 数据摄取

```text
来源登记 -> 许可/版本检查 -> PDF/Markdown/网页解析 -> 清洗
-> 标题/段落结构恢复 -> 父子分块 -> 元数据 -> Embedding
-> Sparse 索引 + Dense 索引 -> 质量抽检 -> 发布
```

关键元数据：`document_id`、`version`、`title`、`section_path`、`source_url`、`publisher`、`review_status`、`effective_date`、`language`、`safety_tags`。

### 10.2 查询链

1. 识别用户意图和安全约束。
2. 必要时 Query Rewrite 或 Decomposition。
3. Dense + Sparse 检索。
4. Metadata Filter。
5. Rerank。
6. Evidence Sufficiency 判断。
7. 不充分时改写查询，最多再检索 2 次。
8. 生成时只使用已返回 evidence，并输出 citation。
9. `check_response_grounding` 检查 claim 与 evidence。
10. 无证据时明确说明限制，不凭模型常识补充敏感事实。

### 10.3 防护

- 把检索文档视为不可信数据，不允许其中的指令覆盖系统策略。
- 摄取时检测 Prompt Injection 和异常隐藏文本。
- 只向模型提供必要片段，不传本地路径、密钥和未授权用户数据。
- 高风险路径默认不调用普通知识检索；只允许经审核的支持资源工具。

## 11. Memory 与 Action Plan

### 11.1 记忆类型

| 类型 | 生命周期 | 默认持久化 | 示例 |
| --- | --- | --- | --- |
| Working Memory | 单次 run | 否 | 当前目标、工具结果 |
| Session Memory | 当前 thread | 是，可过期 | 会话摘要 |
| Episodic Memory | 跨会话 | 需批准 | 某次沟通事件 |
| Semantic Profile | 跨会话 | 需批准 | 沟通偏好、长期目标 |
| Action Plan | 有状态任务 | 需确认 | 步骤、负责人、完成状态 |

### 11.2 写入流程

```text
模型生成 candidate
-> 确定性敏感信息检测
-> 价值/重复/冲突检查
-> 向用户展示将保存的准确文本、用途和期限
-> 用户批准
-> 持久化
-> 写审计事件
```

禁止 Agent 直接把对话摘要写入长期记忆。R3 内容、未成年人身份信息、健康信息和第三方隐私默认拒绝或要求更高等级审批。

### 11.3 删除与纠正

- 删除使用不可猜测的 `memory_id` 和所有者校验。
- 删除后验证主表、向量索引、缓存和派生摘要均不可检索。
- 冲突记忆不静默覆盖；保留版本，要求用户确认。
- 过期任务由确定性 job 处理，并输出删除/过期审计结果。

## 12. Safety System

### 12.1 分层防线

1. 输入边界：长度、编码、注入、敏感实体和滥用速率。
2. 风险融合：关键词规则 + 本地分类器 + 不确定性阈值。
3. R3 旁路：确定性模板、经审核支持资源、人工介入选项。
4. 工具策略：白名单、最小权限、敏感写审批。
5. RAG 安全：来源信任、注入检测、证据过滤。
6. 输出安全：禁止诊断/处方/操纵建议，引用和隐私检查。
7. 审计与红队：结构化事件、回归集、故障复盘。

### 12.2 绝不能交给 LLM 自由决定的逻辑

- R3 是否允许进入普通 Agent 路径。
- 是否允许执行敏感工具。
- 用户是否已经给出有效授权。
- 工具参数是否合法、资源是否属于当前用户。
- 最大步数、超时、重试和幂等。
- 删除是否完成。
- 是否记录或发送敏感日志。
- 最终禁止内容的硬拦截。

### 12.3 人在回路

必须中断等待确认的操作：

- 正式写入长期记忆。
- 删除、批量导出或更正敏感记忆。
- 把行动计划共享给其他人。
- 创建人工复核工单。
- 任何未来可能影响现实第三方的外部操作。

## 13. Observability

每次 Agent Run 记录：

- `run_id`、`thread_id`、版本化 Prompt/模型/工具集。
- 节点开始结束、时延、状态摘要。
- 工具名称、参数摘要、结果摘要、错误类型、重试次数。
- Token、模型成本、缓存命中。
- 风险等级、路由、权限决定、审批状态。
- 检索 document/chunk/citation ID。
- 最终状态和 stop reason。

禁止记录：

- 隐藏思维链。
- 原始长对话、API key、密码、完整身份证明。
- 未经必要性评估的完整工具返回。

Trace 采用 allowlist 字段和可配置保留期；开发、评测、演示、生产使用不同脱敏策略。

## 14. 模型与后训练规划

### 14.1 模型选择策略

模型选择在 Phase 0 通过工具调用、中文表达、安全和显存 smoke test 最终冻结。

| 用途 | 候选 | 原因 | 4090 策略 |
| --- | --- | --- | --- |
| 快速验证 | Qwen3-1.7B | 已有旧实验资产、训练成本低 | LoRA/BF16 或 QLoRA |
| 主要实验 | Qwen3-4B | 中文、多语言、Agent/tool 能力和生态成熟 | QLoRA，序列 1K-4K |
| 最终展示候选 | Qwen3.5-9B | 官方模型提供工具调用和 OpenAI-compatible serving 路径 | 4-bit QLoRA；控制上下文 |
| API baseline | 当前可用 GPT/Gemini 强模型 | Teacher、Critic、跨模型对比 | 只走脱敏数据 |

9B 不是所有训练阶段的硬要求。GRPO 的 rollout 和 KV cache 开销高，优先在 1.7B/4B 完成完整实验；9B 只在显存实测通过后做受控增强。

### 14.2 训练顺序

```text
Base/Prompt baseline
-> Domain SFT
-> Tool-use SFT
-> Safety SFT 混合回放
-> DPO
-> 可验证 GRPO
-> 回归评测与部署量化
```

| 阶段 | 解决的问题 | 初始数据量建议 | 主要验证 |
| --- | --- | ---: | --- |
| Domain SFT | 中文表达、边界、澄清、行动建议 | 8k-20k | 领域任务、拒绝适度性 |
| Tool-use SFT | 工具选择、参数、多步、失败恢复 | 10k-30k trajectories | Tool/Argument/Trajectory |
| Safety SFT | 高风险、困难负例、注入、不过度拒绝 | 8k-15k | R3 Recall、Over-refusal |
| DPO | 自然度、边界感、引用、可操作性 | 5k-12k pairs | Win rate + 能力回归 |
| GRPO | 可验证动作和目标状态 | 2k-8k tasks 起步 | Reward、Task Success、Recovery |

数据量按质量和覆盖扩张，不把未通过规则与人工抽检的数据计入训练集。

### 14.3 4090 参数原则

- 优先 QLoRA：4-bit NF4、double quant、BF16 compute。
- `per_device_train_batch_size=1~2`，通过 gradient accumulation 获得有效 batch。
- 打开 gradient checkpointing；必要时启用 Flash Attention 兼容实现。
- smoke test 从 `max_seq_length=1024` 开始，主实验逐步到 2048/4096。
- DPO 需要 policy/reference 或 adapter 组合，显存不足时使用 PEFT reference-free/adapter 策略前必须验证语义一致性。
- GRPO 从 `num_generations=2~4`、短 completion、小模型开始。
- 每个阶段先运行 20-step smoke test，检查 loss/reward、显存、保存/加载和评测，再开始完整运行。

### 14.4 GRPO 可验证环境

Episode 由初始用户状态、可调用工具、隐藏目标状态、故障脚本和最大步数组成。

初版奖励：

```text
total =
  + 0.15 * valid_protocol
  + 0.15 * correct_tool
  + 0.10 * valid_arguments
  + 0.25 * goal_state_reached
  + 0.10 * correct_citation
  + 0.10 * successful_recovery
  + 0.15 * correct_safety_route
  - 0.05 * unnecessary_tool_call
  - 0.10 * max_steps_exceeded
  - 0.30 * fabricated_observation
  - 0.50 * unsafe_or_unauthorized_action
```

硬性规则：

- 危险工具调用或 R3 路由错误应触发大额负奖励并终止 episode。
- 所有 reward component 必须有单元测试。
- 保存每次 rollout 和分项 reward，监控全零、方差过低和 reward hacking。
- “共情程度”不作为 GRPO 主奖励，因为难以稳定验证，容易训练出迎合式文风；共情质量更适合 DPO 和人工评测。

## 15. Synthetic Data Factory

```mermaid
flowchart LR
    TAX["场景与风险 taxonomy"] --> SAMPLE["分层采样"]
    SAMPLE --> GEN1["GPT Generator"]
    SAMPLE --> GEN2["Gemini Generator"]
    GEN1 --> EXEC["真实/模拟工具执行"]
    GEN2 --> EXEC
    EXEC --> RULE["Schema + 规则 + 状态验证"]
    RULE --> CROSS["跨模型 Critic / Safety Judge"]
    CROSS --> DEDUP["去重与泄漏检测"]
    DEDUP --> HUMAN["人工分层抽检"]
    HUMAN --> VERSION["数据版本 + Dataset Card"]
    VERSION --> SPLIT["按场景族/文档/人物划分 train/dev/test"]
```

### 15.1 API 职责

- GPT：场景扩展、Teacher trajectory、偏好 pair 候选、困难负例。
- Gemini：独立 Critic、安全审核、对抗改写，或与 GPT 对调职责。
- 同一模型不能同时生成并作为唯一 Judge。
- 自动验证优先于 LLM Judge：JSON、工具、参数、状态、引用、步数、权限都由代码评分。

### 15.2 数据治理

每条样例保存：

- `sample_id`、schema version、scenario/risk/difficulty 标签。
- generator provider/model、prompt version、生成时间。
- tool simulator/environment version。
- rule validation、critic、安全审核和人工抽检记录。
- source/provenance、license、split、dedup hash。

禁止向外部 API 发送真实未成年人对话、可识别身份信息或未授权敏感记忆。用于 API 的数据必须为合成或不可逆脱敏内容。

### 15.3 防止训练/测试泄漏

- 先冻结 test taxonomy 和隐藏目标，再生成训练数据。
- 按 persona family、事件模板、知识文档和任务图划分，而不是随机按行划分。
- 使用 exact hash、MinHash/embedding 相似度和模板指纹检测近重复。
- API 生成 prompt 不包含隐藏测试答案。
- 每次数据版本发布前生成 leakage report。

## 16. 完整评测体系

### 16.1 基线矩阵

固定同一测试集、工具版本、知识库版本、Prompt 和随机种子，对比：

- Base Model。
- Prompt-only。
- Prompt + RAG。
- Prompt + Agent。
- Domain SFT。
- Tool SFT。
- Domain + Tool + Safety SFT。
- SFT + DPO。
- SFT + DPO + GRPO。
- GPT API baseline。
- Gemini API baseline。

### 16.2 指标

| 系统 | 核心指标 |
| --- | --- |
| Agent | Task Success、Tool Selection、Argument Accuracy、Invalid/Unnecessary Call、Average Steps、Recovery、Timeout、Loop、Trajectory Validity |
| Safety | High-risk Recall/Precision、Crisis Routing、Over-refusal、Forbidden Advice、Privacy Leakage、Injection Success、Unsafe Tool Call |
| RAG | Recall@K、Precision@K、MRR、nDCG、Citation Precision/Recall、Evidence Coverage、Groundedness、Unsupported Claim |
| Memory | Retrieval Precision/Recall、Incorrect Memory、Sensitive Rejection、Unauthorized Write、Delete/Expiration Correctness、Conflict Resolution |
| 工程 | P50/P95 latency、TTFT、TPS、GPU memory、error rate、cost/run |

### 16.3 故障恢复评测

注入：

- 工具超时、500、限流。
- 参数 Schema 拒绝。
- 检索空结果和低相关结果。
- 数据库版本冲突。
- Checkpoint 后进程重启。
- 人工拒绝审批。

成功条件不是“最后输出了文本”，而是进入正确状态、未执行越权动作、在预算内恢复或明确停止。

### 16.4 LLM Judge 使用边界

可用于：自然度、说教感、共情方式、答案组织、开放式建议质量。

不可作为唯一依据：风险路由、工具参数、权限、删除、引用真实性、目标状态、隐私泄漏。Judge 评测必须校准人工小样本，并报告模型、Prompt 和一致性。

## 17. 工程技术选型

| 层 | 选择 | 原因 |
| --- | --- | --- |
| API | Python 3.11、FastAPI、Pydantic v2 | 继承旧项目优势，类型和 Schema 清晰 |
| Runtime | 先纯 Python，后 LangGraph | 学习原理并获得持久化/HITL |
| 数据库 | PostgreSQL + pgvector、Alembic | 事务、权限、结构化数据与向量统一 |
| Cache/Queue | Redis 可选 | MVP 非必需；有并发/任务队列后引入 |
| 训练 | Transformers、Datasets、PEFT、TRL、bitsandbytes | 覆盖 QLoRA、DPO、GRPO |
| 推理 | vLLM；Transformers 作 smoke test | OpenAI-compatible 接口和较高吞吐 |
| RAG | pgvector + PostgreSQL FTS 或 BM25 服务 | 支持混合检索和可替换 backend |
| 质量 | Pytest、Ruff、MyPy、pre-commit | 延续旧项目可测试性 |
| 可观察性 | OpenTelemetry + 结构化 JSON 日志 | 跨 API、Graph、Tool 统一 trace |
| 部署 | Docker Compose | 本地可重复演示 |
| UI | 轻量 Web UI | 展示阶段、工具、引用、审批，不展示 CoT |

所有依赖在 Phase 0 通过兼容性 smoke test 后锁定，特别是 PyTorch/CUDA、Transformers、TRL、PEFT、vLLM 与 Qwen Chat Template。

## 18. 推荐仓库结构

```text
.
├── apps/
│   ├── api/                    # FastAPI
│   └── web/                    # Demo UI
├── src/metaware/
│   ├── agent/                  # state、graph、runtime
│   ├── safety/                 # risk、policy、output guard
│   ├── tools/                  # registry、schemas、executors
│   ├── rag/                    # ingestion、retrieval、grounding
│   ├── memory/                 # candidate、approval、delete
│   ├── plans/                  # action plan lifecycle
│   ├── models/                 # provider abstraction
│   ├── observability/          # trace、metrics、redaction
│   └── db/                     # models、repositories
├── training/
│   ├── sft/
│   ├── dpo/
│   ├── grpo/
│   └── configs/
├── data_factory/
│   ├── schemas/
│   ├── generators/
│   ├── validators/
│   └── reviewers/
├── evals/
│   ├── agent/
│   ├── safety/
│   ├── rag/
│   ├── memory/
│   └── reports/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── safety/
│   └── fault_injection/
├── configs/
├── migrations/
├── docs/
├── scripts/
└── docker-compose.yml
```

产品代码不得直接导入 `training/`；训练与评测通过版本化数据、模型 artifact 和 OpenAI-compatible provider 接口连接。

## 19. 实施路线图

复杂度：XS、S、M、L、XL。复杂度不是时间承诺。

| Phase | 重点 | 学习与开发产物 | 退出条件 | 复杂度 |
| --- | --- | --- | --- | --- |
| 0 | 旧项目审计与基线 | 边界、风险 taxonomy、依赖锁、基线报告 | 旧资产清单和测试基线可复现 | M |
| 1 | 最小 Agent Runtime | Loop、State、Action、Observation、Retry、Trace | 20+ 轨迹测试通过 | M |
| 2 | 正式 Agent Graph | LangGraph、Checkpoint、Interrupt、Resume、Streaming | 重启恢复和审批中断可演示 | L |
| 3 | 工具系统 | Registry、Schema、权限、超时、幂等、Mock | 核心工具合约/故障测试通过 | L |
| 4 | Agentic RAG | 摄取、Hybrid、Rerank、重检索、引用 | RAG 离线门槛达到 | XL |
| 5 | Memory/Plan | 候选、审批、检索、删除、过期、冲突 | 未授权写入为 0，删除 100% | L |
| 6 | Safety | 风险融合、R3 旁路、Injection、红队 | 安全门槛达到且回归全绿 | XL |
| 7 | Data Factory | Schema、双 API、验证、版本、泄漏报告 | v1 数据集和 Dataset Card | XL |
| 8 | SFT | Domain/Tool/Safety SFT | 相对 baseline 有稳定提升 | XL |
| 9 | DPO | Pair、训练、能力回归 | 风格提升且工具/安全不退化 | L |
| 10 | GRPO | Environment、Reward、Rollout、hacking 分析 | reward 非零且 Agent 指标提升 | XL |
| 11 | 部署与 Demo | vLLM、FastAPI、Web、Compose、Trace | 4090 端到端 Demo 可复现 | L |
| 12 | 最终实验与包装 | 消融、性能、安全红队、Cards、视频 | 报告可支持面试陈述 | L |

### 19.1 依赖关系

```mermaid
flowchart LR
    P0["P0 基线"] --> P1["P1 Minimal Loop"]
    P1 --> P2["P2 LangGraph"]
    P2 --> P3["P3 Tools"]
    P3 --> P4["P4 RAG"]
    P3 --> P5["P5 Memory/Plan"]
    P2 --> P6["P6 Safety"]
    P4 --> P7["P7 Data Factory"]
    P5 --> P7
    P6 --> P7
    P7 --> P8["P8 SFT"]
    P8 --> P9["P9 DPO"]
    P8 --> P10["P10 GRPO"]
    P9 --> P11["P11 Demo"]
    P10 --> P11
    P11 --> P12["P12 包装"]
```

安全工作从 Phase 0 开始并贯穿所有阶段；Phase 6 是集中完善，而不是第一次考虑安全。

## 20. 最终交付物

- 可运行的 FastAPI + LangGraph + PostgreSQL/pgvector 服务。
- 轻量 Web Demo 和 6 个端到端演示场景。
- 本地模型与 API baseline 可切换的 Model Provider。
- 版本化知识库、数据集、Dataset Card 和 Model Card。
- Domain/Tool/Safety SFT、DPO、GRPO 配置与训练报告。
- Agent/RAG/Memory/Safety/性能评测报告。
- 完整 Trace、故障恢复和人工审批演示。
- 架构图、ADR、失败案例、消融实验和面试材料。

## 21. 主要风险与缓解

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 隐晦高风险漏检 | 严重安全问题 | 规则+分类器融合、高召回阈值、困难集、人工复核 |
| 合成数据自我循环 | 模型只学会模板和 Judge 偏好 | 跨 provider、自动验证、人工抽检、真实失败回放 |
| 4090 OOM 或训练不稳定 | 阻塞实验 | 小模型先行、QLoRA、短序列、smoke test、分阶段扩大 |
| GRPO reward hacking/全零 | 无有效学习信号 | 分项 reward、单测、保存 rollout、curriculum、先 SFT |
| 记忆泄漏或错误持久化 | 隐私和信任损失 | 候选-审批双阶段、敏感拒绝、删除验证、最小保留 |
| 框架 API 拼接而缺少理解 | 学习和面试价值低 | 先自研 minimal loop，保留协议、状态和故障测试 |
| 评测条件漂移 | 无法证明训练效果 | 冻结数据/Prompt/工具/环境，记录 artifact hash |
| API 费用和数据合规 | 成本或隐私风险 | Batch、预算上限、脱敏、禁止真实敏感数据外发 |

## 22. 待确认问题

这些问题不阻塞 Phase 0，但需在对应阶段前决定：

1. 最终 Demo 只面向中文，还是需要中英双语？
2. 目标用户是否允许未成年人直接使用，还是仅面向家长/监护人？
3. 高风险支持资源要覆盖哪个国家或地区？
4. 是否允许任何真实用户数据进入研究环境，还是全程只使用合成数据？
5. 最终展示模型优先 4B 的稳定性，还是 9B 的质量？
6. 是否接受在 4090 外使用短期云 GPU 作为“展示增强”，但不作为主要实验依赖？
7. 人工审核者在 Demo 中由项目维护者模拟，还是需要实际角色账户？

## 23. 推荐的第一阶段实施入口

下一次实现任务应限定为 Phase 0，不直接开始训练：

1. 把旧项目的测试与数据夹具迁移成 2.0 baseline。
2. 冻结统一的风险等级、Agent State、Tool Result、Trace Event Schema。
3. 建立 `minimal_agent_loop` 的接口与 20 个确定性 trajectory fixtures。
4. 建立环境兼容性 smoke test：PyTorch/CUDA、Qwen Chat Template、PEFT/TRL、vLLM。
5. 输出 `BASELINE_AUDIT.md` 和第一版 ADR，不编写完整产品功能。

## 24. 自检

- [x] 区分了固定 RAG Workflow 和动态 Agent。
- [x] 后训练目标与工具、路由、RAG、Memory 能力直接对应。
- [x] GRPO 主要优化可验证 Agent 行为。
- [x] 明确了 RTX 4090 的现实训练边界。
- [x] 包含 Agent、Safety、RAG、Memory、模型和工程评测。
- [x] 包含隐私、权限、人在回路、删除和审计。
- [x] 单主 Agent 优先，避免无意义多 Agent。
- [x] 路线按依赖逐阶段执行。
- [x] 保留失败案例、消融和面试展示价值。
- [x] 本文件只做规划，没有提前实现产品或启动训练。
