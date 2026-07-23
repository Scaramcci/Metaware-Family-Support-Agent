# 系统架构设计

> 上位规划：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)  
> Agent 细节：[AGENT_DESIGN.md](./AGENT_DESIGN.md)  
> 安全细节：[SAFETY_AND_THREAT_MODEL.md](./SAFETY_AND_THREAT_MODEL.md)

## 1. 架构目标

- 普通任务动态，安全边界确定。
- 所有外部动作可验证、可追踪、可拒绝。
- Agent 可以暂停、恢复、重试和失败终止。
- 数据、模型、工具、Prompt 和评测版本可追溯。
- 本地模型和 API 模型通过统一 Provider 切换。

## 2. 系统上下文

```mermaid
flowchart TB
    USER["用户/演示者"] --> WEB["Web Demo"]
    WEB --> API["FastAPI"]
    REVIEWER["人工审核者"] --> REVIEW_UI["Review UI/API"]
    REVIEW_UI --> API

    API --> AUTH["身份、同意、限流"]
    AUTH --> SAFETY["Input Safety + Risk Gate"]
    SAFETY -->|R3| CRISIS["Crisis Bypass"]
    SAFETY -->|R0/R1/R2| AGENT["LangGraph Runtime"]

    AGENT --> PROVIDER["Model Provider"]
    PROVIDER --> LOCAL["Local vLLM"]
    PROVIDER --> EXT["GPT/Gemini Baseline"]
    AGENT --> POLICY["Tool Policy"]
    POLICY --> TOOLBOX["Tool Services"]
    TOOLBOX --> PG["PostgreSQL + pgvector"]
    TOOLBOX --> SUPPORT["Reviewed Support Resources"]

    AGENT --> CHECKPOINT["Postgres Checkpointer"]
    API --> OTEL["Trace/Metric/Log"]
    AGENT --> OTEL
    TOOLBOX --> OTEL
```

## 3. 组件边界

| 组件 | 输入 | 输出 | 不负责 |
| --- | --- | --- | --- |
| API | HTTP request | versioned response/event stream | Agent 决策 |
| Auth/Consent | actor/session | identity scope、consent | 风险判断 |
| Risk Gate | 脱敏文本、上下文摘要 | R0-R3、signals、route | 生成普通建议 |
| Agent Runtime | AgentState | state transition、action | 直接访问 DB |
| Model Provider | messages、tools、policy hints | structured model output | 权限决定 |
| Tool Policy | actor、tool、args、risk | allow/deny/approval | 执行业务逻辑 |
| Tool Service | validated command/query | ToolResult | 模型推理 |
| RAG | query、filters | evidence/citations | 长期记忆 |
| Memory | owner、candidate/command | memory version/result | 自动授权 |
| Observability | typed event | trace/metric/log | 保存隐藏 CoT |

## 4. Agent Graph

```mermaid
flowchart TD
    A["validate_input"] --> B["risk_gate"]
    B -->|R3| C["crisis_bypass"]
    B -->|R0| D["clarify"]
    B -->|R1/R2| E["plan"]
    D --> W["wait_user"]
    W --> B
    E --> F["select_action"]
    F --> G["tool_policy"]
    G -->|approval| H["interrupt_for_approval"]
    H -->|approved| I["execute_tool"]
    H -->|rejected| J["replan"]
    G -->|allow| I
    G -->|deny| J
    I --> K["observe"]
    K -->|goal incomplete| J
    K -->|goal complete| L["compose"]
    J --> F
    L --> M["grounding_check"]
    M -->|fail| J
    M -->|pass| N["final_safety_guard"]
    N --> O["completed"]
```

## 5. 数据架构

### 5.1 事实主库

PostgreSQL 保存：

- 用户与同意。
- thread/message/session summary。
- Agent run/checkpoint/event。
- Tool call/approval/audit。
- 文档/chunk/citation。
- memory candidate/memory/version。
- action plan/item/version。

pgvector 只保存与主记录绑定的 embedding。删除主记录时必须同步删除或失效对应向量。

### 5.2 关键一致性规则

- `owner_id` 是所有用户数据访问的强制过滤条件。
- 写工具要求 `idempotency_key`。
- Memory/Plan 使用乐观锁版本，冲突不静默覆盖。
- Checkpoint 和外部写操作之间使用 outbox/idempotency，防止恢复后重复执行。
- Trace 只引用 `message_id/chunk_id`，不复制完整敏感文本。

## 6. Model Provider

统一接口至少包含：

```python
generate(messages, tools, response_schema, model_config) -> ModelOutput
stream(...) -> AsyncIterator[ModelEvent]
health() -> ProviderHealth
```

Provider 层负责：

- 本地 vLLM、GPT、Gemini 的消息格式转换。
- 原生 tool calling 与 JSON Schema 适配。
- usage、latency、provider request id。
- 超时、限流、重试和错误归一化。

Provider 层不负责：

- 判断工具是否允许。
- 保存用户数据。
- 判定 R3 最终路径。

## 7. Human-in-the-loop

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Agent
    participant P as Tool Policy
    participant C as Checkpointer
    participant T as Tool

    A->>P: 请求 approve_memory
    P-->>A: 需要用户批准
    A->>C: 保存 checkpoint
    A-->>U: 展示准确内容、用途、期限
    U->>A: 批准/拒绝
    A->>C: 使用同一 thread_id 恢复
    alt 批准
        A->>T: 带 idempotency_key 执行
        T-->>A: memory_id/version
    else 拒绝
        A->>A: replan，不写入
    end
```

中断前发生的副作用必须幂等，因为恢复时节点可能重新执行。

## 8. Observability

Trace 层级：

```text
HTTP request
└── agent run
    ├── graph node
    ├── model call
    ├── tool policy decision
    ├── tool call
    ├── approval
    └── final result
```

事件使用版本化 Schema，关键字段包括 `trace_id`、`run_id`、`node`、`status`、`duration_ms`、`error_code`、`model_version`、`tool_version`、`risk_level`。

## 9. 部署拓扑

### MVP

- `web`
- `api`
- `postgres + pgvector`
- `local-model`（需要 GPU 时单独启动）

### 完整版

- 增加 worker/queue、Redis、OpenTelemetry Collector、对象存储。
- 训练环境与产品网络隔离。
- Data Factory 使用单独密钥、数据库和预算。

## 10. 关键技术决策

- 单主 Agent，避免多 Agent 上下文和权限扩散。
- Postgres 同时承担结构化事实与向量元数据主库。
- LangGraph 解决长运行状态、Checkpoint、Interrupt/Resume，不替代业务层。
- 高风险路由放在 Graph 前，并在最终输出再次校验。
- 本地/API 模型兼容 OpenAI-style 接口，但内部使用自有领域类型。

## 11. 架构验收

- [ ] R3 在模型服务不可用时仍能进入安全路径。
- [ ] 进程在工具调用前后崩溃均不会重复敏感写入。
- [ ] 任意工具都无法绕过 owner scope 和权限。
- [ ] 本地/API Provider 切换不改变 AgentState 和 Tool Schema。
- [ ] Trace 可定位模型、Prompt、工具、数据和 checkpoint 版本。
- [ ] 删除用户记忆后，主库、向量、缓存和引用均不可检索。
