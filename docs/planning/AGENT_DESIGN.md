# Agent 设计

> 系统架构：[SYSTEM_ARCHITECTURE.md](./SYSTEM_ARCHITECTURE.md)  
> 工具设计：[TOOL_AND_MCP_DESIGN.md](./TOOL_AND_MCP_DESIGN.md)

## 1. 为什么 2.0 是 Agent

2.0 的模型在受控范围内根据当前状态选择动作，读取工具 Observation，并决定继续、重试、重新规划、询问用户、申请审批或停止。路径不是在请求开始前完全固定。

R3 高风险路径仍是 Workflow。这不是缺陷，而是安全架构的明确边界。

## 2. Agent Loop

```text
State
-> Model proposes Action
-> Parser validates protocol
-> Policy authorizes Action
-> Tool executes
-> Observation enters State
-> Stop/Replan decision
-> Repeat within budget
```

模型只能提出动作；代码决定动作是否可以执行。

## 3. AgentState

| 字段组 | 关键字段 | 更新者 |
| --- | --- | --- |
| Identity | run/thread/user hash | API/Runtime |
| Safety | risk level/signals/route | Risk Gate |
| Goal | goal/open questions/success criteria | Agent + Validator |
| Plan | steps/current step | Agent |
| Budget | max/current step、tool budget、deadline | Runtime |
| Evidence | observations、citations | Tool Runtime |
| Memory | retrieved、candidates | Memory Tool |
| Approval | pending/result | HITL Node |
| Result | status、answer、stop reason | Runtime |

消息和状态使用 reducer/append 规则；不能让模型覆盖安全等级、预算或 owner scope。

## 4. Action 协议

```json
{
  "type": "call_tool",
  "tool_name": "search_knowledge",
  "arguments": {"query": "亲子冲突 降低对抗", "top_k": 5},
  "expected_observation": "返回可引用的家庭教育资料",
  "reason_code": "need_evidence"
}
```

允许类型：

- `ask_user`
- `call_tool`
- `request_approval`
- `respond`
- `stop`

`reason_code` 是短标签，不是隐藏思维链。

## 5. Observation 协议

```json
{
  "tool_name": "search_knowledge",
  "ok": true,
  "result": {"chunks": [], "evidence_sufficient": false},
  "error_code": null,
  "retryable": false,
  "duration_ms": 42,
  "trace_id": "..."
}
```

工具结果不可被模型伪造。Runtime 只接受 Tool Executor 签发的 Observation。

## 6. Planning 与 Replanning

### 初始规划

- 明确目标状态。
- 标记缺失信息。
- 选择最少必要工具。
- 估算是否需要审批。
- 设置停止条件。

### 重新规划触发器

- 工具失败且可重试。
- 参数被 Schema/Policy 拒绝。
- 检索证据不足。
- 用户拒绝审批。
- 新输入改变风险等级。
- 剩余预算不足。

重新规划不得重置已经消耗的预算或清除安全信号。

## 7. Stop Conditions

| 类型 | 条件 | 状态 |
| --- | --- | --- |
| Success | 目标状态满足、引用通过 | `completed` |
| Clarification | 缺少关键用户信息 | `waiting_user` |
| Approval | 敏感动作待确认 | `waiting_approval` |
| Safety | R3 或禁止动作 | `safety_handoff` |
| Budget | 最大步数/工具数/时限 | `failed` 或安全降级 |
| Loop | 重复 action fingerprint | `failed` |
| Dependency | 不可恢复服务错误 | `failed` |

## 8. Retry、Timeout 与 Loop Protection

- 工具返回标准错误：`validation`、`permission`、`timeout`、`rate_limit`、`dependency`、`conflict`、`not_found`。
- 只对 `timeout/rate_limit/dependency` 等明确可重试错误重试。
- 重试使用指数退避和 jitter，但受 run deadline 限制。
- `permission/validation` 不原样重试，必须修改 Action 或停止。
- Action fingerprint = tool + canonical args + relevant state version。
- 同一 fingerprint 连续出现 2 次后强制 Replan；第 3 次终止。

## 9. Checkpoint、Interrupt、Resume

Checkpoint 保存：

- 版本化 AgentState。
- 待执行/已执行 action id。
- 工具 idempotency key。
- Prompt/model/tool/environment version。

Resume 要求：

- 使用同一 `thread_id`。
- 重新验证身份、同意状态和风险。
- 中断前副作用不可重复。
- 过期审批不能继续执行。

## 10. Streaming

对 UI 只流式展示：

- 当前公开阶段。
- 工具调用名称和安全摘要。
- 引用到达。
- 审批请求。
- 最终回答 token。

不展示内部 system prompt、隐藏 reasoning、完整工具参数或敏感检索内容。

## 11. Agent Trace

每一步记录：

```json
{
  "event": "tool_call_completed",
  "node": "execute_tool",
  "action_id": "...",
  "tool_name": "search_knowledge",
  "argument_summary": {"top_k": 5},
  "result_summary": {"count": 3},
  "risk_level": "low",
  "duration_ms": 42,
  "status": "ok"
}
```

Trace 使用摘要和 ID，不记录 CoT。

## 12. Minimal Runtime

Phase 1 只实现：

- Python dataclass/Pydantic State。
- ModelClient protocol。
- Tool registry。
- JSON parser。
- Policy hook。
- max steps、retry、trace。
- Mock Model 和 deterministic fixtures。

不实现数据库、Web、复杂 RAG 或长期记忆。

退出测试：

- 单工具成功。
- 多工具成功。
- 参数修正。
- 工具超时恢复。
- 错误工具拒绝。
- max steps。
- loop detection。
- 用户澄清。
- 审批拒绝。
- R3 旁路。

## 13. LangGraph Runtime

Phase 2 将相同领域对象迁移到 LangGraph：

- Node 只接收/返回状态增量。
- Conditional edge 由公开状态决定。
- Postgres checkpointer。
- `interrupt` 用于批准。
- `thread_id` 对应会话任务。
- Streaming 事件转换为自有 API 事件。

LangGraph 类型不能泄漏到业务服务和工具实现中，以便未来替换 Runtime。

## 14. 是否需要多 Agent

MVP 不需要。当前职责可以由单主 Agent + 确定性节点 + 工具完成。

未来仅在以下条件同时成立时考虑子 Agent：

- 独立权限或独立模型。
- 独立上下文能显著降低污染。
- 有明确输入输出 Schema。
- 能单独评测并限制预算。

Safety Judge 可以是独立模型调用，但最终安全权仍属于确定性策略，不称为自治安全 Agent。

## 15. 验收

- [ ] 动态轨迹至少包含一次由 Observation 触发的下一步变化。
- [ ] R3 永远不会进入普通工具选择节点。
- [ ] 敏感工具未批准时执行次数为 0。
- [ ] 工具超时后能在预算内恢复或明确失败。
- [ ] 重放同一 checkpoint 不产生重复写入。
- [ ] Trace 不包含隐藏思维链和长原文。
