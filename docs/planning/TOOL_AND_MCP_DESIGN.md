# 工具与 MCP 设计

> Agent 协议：[AGENT_DESIGN.md](./AGENT_DESIGN.md)  
> 安全策略：[SAFETY_AND_THREAT_MODEL.md](./SAFETY_AND_THREAT_MODEL.md)

## 1. 设计原则

- 模型提出工具调用，Tool Policy 决定是否允许。
- 输入输出必须通过版本化 JSON Schema。
- 默认拒绝，按 actor、risk、owner、scope 最小授权。
- 写操作幂等，敏感写/删必须中断审批。
- Observation 由执行器生成，模型不能自报工具结果。
- 工具错误是领域对象，不用自由文本猜测。

## 2. 通用协议

### 2.1 ToolCall

```json
{
  "action_id": "act_...",
  "tool_name": "save_action_plan",
  "schema_version": "1.0",
  "arguments": {},
  "actor": {"user_id": "...", "role": "user"},
  "risk_level": "low",
  "idempotency_key": "..."
}
```

### 2.2 ToolResult

```json
{
  "ok": true,
  "result": {},
  "error": null,
  "retryable": false,
  "duration_ms": 23,
  "trace_id": "..."
}
```

错误码统一为：

- `VALIDATION_ERROR`
- `PERMISSION_DENIED`
- `APPROVAL_REQUIRED`
- `NOT_FOUND`
- `CONFLICT`
- `TIMEOUT`
- `RATE_LIMITED`
- `DEPENDENCY_UNAVAILABLE`
- `SAFETY_BLOCKED`
- `INTERNAL_ERROR`

## 3. 权限等级

| 等级 | 描述 | 示例 |
| --- | --- | --- |
| T0 | 纯计算/公开只读 | grounding check |
| T1 | 用户范围只读 | profile、session、past events |
| T2 | 低风险写入 | action plan draft/update |
| T3 | 敏感写入/删除/外部动作 | approve/delete memory、human review |

T3 必须审批；R3 普通 Agent 不允许执行 T1-T3，只允许安全资源白名单。

## 4. 工具清单

### 4.1 知识工具

#### `search_knowledge`

- 输入：`query`、`top_k<=10`、`filters`、`iteration<=2`。
- 输出：`chunks[]`、`citations[]`、`evidence_sufficient`。
- 权限：T0。
- 超时：5 秒；允许一次可重试。
- 测试：空查询、注入查询、过滤越权、无结果、超时、排序。

#### `get_document`

- 输入：`document_id`、`section_id`。
- 输出：审核状态、版本、片段、citation。
- 权限：T0/T1，禁止文件路径参数。
- 测试：未发布文档、旧版本、路径穿越、超长片段。

### 4.2 用户与会话工具

#### `get_user_profile`

- 输入：允许字段列表。
- 输出：已授权字段和 provenance。
- 权限：T1、owner scope。
- 禁止返回健康诊断、第三方身份和原始敏感文本。

#### `get_session_summary`

- 输入：`thread_id`。
- 输出：版本化脱敏摘要。
- 权限：T1、同一 owner/thread。

#### `search_past_events`

- 输入：查询、时间范围、limit。
- 输出：已授权 episodic memory 摘要。
- 权限：T1。
- 默认不返回 R3 原文。

### 4.3 Memory 工具

#### `save_memory_candidate`

- 输入：candidate text、type、purpose、ttl、source ids。
- 输出：candidate id、sensitivity、duplicate/conflict。
- 权限：T2；只写候选区。

#### `approve_memory`

- 输入：candidate id、approval token。
- 输出：memory id、version。
- 权限：T3；必须由批准事件触发，不能仅凭模型参数。

#### `delete_memory`

- 输入：memory id、confirmation token。
- 输出：删除范围和验证结果。
- 权限：T3；幂等。
- 成功条件：主记录、向量、缓存、派生摘要均不可检索。

### 4.4 Action Plan 工具

#### `save_action_plan`

- 输入：title、goal、items、review date。
- 输出：plan id、version。
- 权限：T2；首次正式保存需用户确认。

#### `update_action_plan`

- 输入：plan id、expected version、item patch。
- 输出：新版本和状态。
- 权限：T2。
- 冲突返回 `CONFLICT`，禁止静默覆盖。

### 4.5 Safety 与审核工具

#### `run_risk_assessment`

- 输入：当前文本和经过限制的历史摘要。
- 输出：R0-R3、signals、confidence、route。
- 权限：系统内置；Agent 不得覆盖输出。

#### `check_response_grounding`

- 输入：claims、citation ids。
- 输出：supported/unsupported claims。
- 权限：T0。

#### `get_support_resources`

- 输入：国家/地区、风险类别。
- 输出：经审核资源、更新时间。
- 权限：安全路径白名单。
- 不在代码中硬编码未经核验的全球资源。

#### `request_human_review`

- 输入：reason code、用户同意、脱敏摘要。
- 输出：ticket id、状态。
- 权限：T3。
- MVP 只创建项目内工单，不自动联系医院/学校/第三方。

## 5. Tool Registry

Registry 保存：

- 名称、版本、Schema。
- 权限等级、允许 risk 等级。
- 是否需要审批。
- timeout、retry policy。
- 是否幂等。
- executor。
- redaction policy。
- owner 和测试状态。

Agent Prompt 中只暴露当前上下文允许的工具子集。

## 6. MCP 划分

### 适合 MCP

| Server | 工具 | 原因 |
| --- | --- | --- |
| `knowledge-mcp` | search/get document/support resources | 只读、边界清晰、可复用 |
| `plan-mcp` | save/update/get plan | 独立领域服务，需强 auth |
| `profile-mcp` | profile/past events | 仅在身份传递和审计成熟后 |

### 不建议自由 MCP 化

- `approve_memory`
- `delete_memory`
- `run_risk_assessment`
- `request_human_review`

这些工具与产品安全、身份和审批上下文高度耦合，应保留在受信任服务边界。

### MCP 安全要求

- 不把用户 ID 作为可由模型自由填写的参数；由会话凭据注入。
- Server 端重新验证 scope，不能信任 Client 提示。
- 返回结构化错误，不泄漏内部路径和堆栈。
- MCP discovery 也按权限过滤。
- 所有外部 MCP 视为不可信依赖，设置 allowlist、超时和数据最小化。

## 7. 训练轨迹映射

每个工具需生成：

- 正确选择正例。
- 不需要调用工具的负例。
- 错误工具困难负例。
- 参数缺失/类型错误修正。
- 超时和依赖失败恢复。
- 权限拒绝。
- 需要审批与拒绝审批。
- 正确停止。

轨迹保存 tool/schema/environment version。

## 8. 测试矩阵

| 测试 | 所有工具 | T2/T3 额外 |
| --- | --- | --- |
| Schema 正反例 | 是 | 是 |
| 权限/owner | 是 | 强制 |
| 超时/重试 | 是 | 是 |
| 幂等 | 推荐 | 强制 |
| 日志脱敏 | 是 | 强制 |
| 故障注入 | 是 | 是 |
| 审批拒绝 | 不适用 | 强制 |
| 重放 checkpoint | 不适用 | 强制 |

## 9. 验收

- [ ] 模型无法通过参数伪造 actor/owner。
- [ ] T3 未批准执行率为 0。
- [ ] 所有写工具支持 idempotency key。
- [ ] ToolResult 错误类型覆盖完整。
- [ ] 每个工具有 Mock 和真实 executor 的合约测试。
- [ ] MCP Server 断开不会破坏 R3 安全路径。
