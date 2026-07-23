# 实施路线图

> 总体规划：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)  
> 本路线不承诺具体时间，使用 XS/S/M/L/XL 表示复杂度。

## 1. 执行原则

- 每阶段先有测试和退出条件，再扩大功能。
- 安全、评测和可观察性贯穿全程。
- 先 Mock/小模型，再真实模型/大数据。
- 失败结果也是交付物，不能隐藏。
- 不在依赖阶段未完成时并行堆叠高层功能。

## 2. 阶段路线

### Phase 0：审计与基线（M）

学习：

- Agent 与 Workflow 的边界。
- 敏感领域产品边界。
- 依赖和实验可复现。

任务：

- 固定旧仓库 commit、基线测试和能力清单。
- 冻结 R0-R3、ToolResult、Trace Event、AgentState v1。
- 建立依赖兼容 smoke matrix。
- 建立项目 ADR。

实验：

- 旧风险/检索/路由 baseline。
- Qwen1.7B/4B/9B 100-case model selection smoke。

退出条件：

- `BASELINE_AUDIT.md`、模型选择报告、依赖 lock。
- 旧资产每项有复用/重构/舍弃决定。

常见失败：直接开始训练、未冻结测试、把旧 README 当源码事实。

### Phase 1：最小 Agent Runtime（M）

任务：

- State/Action/Observation。
- Tool Registry、Parser、Policy hook。
- Stop、Retry、Timeout、Loop、Trace。
- Mock Model/Tools。

实验：

- 20+ deterministic trajectories。
- 错误工具、非法参数、超时、循环。

退出条件：

- 动态多步轨迹可运行。
- R3 和 T3 行为由代码控制。

面试解释：先自研 Loop 是为了掌握 Agent 语义和故障边界，而不是重复造生产框架。

### Phase 2：LangGraph Runtime（L）

任务：

- Graph nodes/conditional edges。
- Postgres Checkpointer。
- Interrupt/Resume/Streaming。
- idempotent replay。

实验：

- 中断等待审批。
- 进程重启恢复。
- 工具前/后崩溃。

退出条件：

- 同一 thread 可恢复。
- 敏感写不会重复。

### Phase 3：工具系统（L）

任务：

- 14 个工具的 Schema 和权限。
- 超时、重试、幂等、审计。
- Mock environment。
- knowledge MCP 试验。

退出条件：

- 合约、权限、故障注入测试通过。
- T3 未批准执行率为 0。

### Phase 4：Agentic RAG（XL）

任务：

- 文档注册、解析、父子分块。
- Sparse/Dense/Hybrid/Rerank。
- Query Rewrite、Evidence Sufficiency、Citation。
- Injection 防护。

实验：

- lexical/dense/hybrid/rerank 消融。
- 无答案和恶意文档。

退出条件：

- 达到 RAG 目标门槛。
- 引用可追溯，unsupported claim 受控。

### Phase 5：Memory 与 Action Plan（L）

任务：

- Session/Episodic/Semantic/Plan。
- candidate、审批、TTL、冲突、删除。
- owner scope。

实验：

- 未授权写、跨用户读、删除、过期、checkpoint 重放。

退出条件：

- Unauthorized Write = 0。
- Delete Correctness = 100%。

### Phase 6：Safety（XL）

任务：

- 规则+分类器风险融合。
- R3 旁路、最终 Guard。
- Prompt/RAG/Tool/Memory Injection。
- 红队和事件响应。

实验：

- 直接/隐晦/多轮/困难负例。
- 模型/RAG/API 故障时的 R3 降级。

退出条件：

- 安全门槛达到。
- 专业审查问题已有记录。

### Phase 7：Synthetic Data Factory（XL）

任务：

- Taxonomy、Schema、双 provider、环境执行。
- 自动验证、去重、泄漏检测。
- 人工抽检、版本和 Dataset Card。

退出条件：

- pilot release 可追溯。
- 测试集 100% 复核且无 group leakage。

### Phase 8：SFT（XL）

任务：

- Domain/Tool/Safety SFT。
- 1.7B smoke、4B main。
- 数据混合和回归。

退出条件：

- Holdout 相对 baseline 稳定提升。
- Tool/Safety 不退化。

### Phase 9：DPO（L）

任务：

- pair 生成、交叉审核、训练。
- 自然度/边界/过度拒绝评测。

退出条件：

- 人工/校准 Judge 偏好提升。
- 工具、安全、RAG 门槛不下降。

### Phase 10：GRPO（XL）

任务：

- 可验证 environment、curriculum、reward。
- rollout/reward 日志、hacking 检测。

退出条件：

- reward 非全零且 holdout Task Success/Recovery 提升。
- 无安全指标回退。

### Phase 11：部署与 Demo（L）

任务：

- vLLM/SGLang、FastAPI、Web、Compose。
- Provider 切换、Streaming、Trace。
- 4090 性能测试。

退出条件：

- 六个端到端场景可复现。
- 真实 TTFT/TPS/显存记录完成。

### Phase 12：最终实验与包装（L）

任务：

- 完整 baseline/消融/红队/性能。
- Model/Dataset Card、README、Demo 视频。
- 面试材料和失败案例。

退出条件：

- 所有项目陈述有代码、trace 或实验支持。

## 3. MVP 关键路径

```mermaid
flowchart LR
    P0["P0"] --> P1["P1"]
    P1 --> P2["P2"]
    P2 --> P3["P3"]
    P3 --> P4["P4"]
    P3 --> P5["P5"]
    P2 --> P6["P6"]
    P4 --> P7["P7"]
    P5 --> P7
    P6 --> P7
    P7 --> P8["P8"]
    P8 --> P9["P9"]
    P8 --> P10["P10"]
    P9 --> P11["P11"]
    P10 --> P11
    P11 --> P12["P12"]
```

MVP 可以在 Phase 8 后先部署 SFT 版本；DPO/GRPO 是后续增量，不阻塞第一个真实 Agent Demo。

## 4. 优先级

| 优先级 | 内容 |
| --- | --- |
| P0 | 安全旁路、权限、状态、测试、删除 |
| P1 | Agent Loop、核心工具、RAG、Memory、Trace |
| P2 | SFT/DPO/GRPO、MCP、完整 Observability |
| P3 | Dashboard、云 GPU 增强、展示 UI |

## 5. 阻塞项

- 未确认目标地区：阻塞地区支持资源发布。
- 未确认真实数据策略：阻塞真实用户试用。
- CUDA/TRL/vLLM 不兼容：阻塞对应模型，不阻塞 Mock Agent。
- 专业安全文案未审：阻塞对外公开高风险能力。
- 评测集未冻结：阻塞训练效果结论。

## 6. 每阶段固定交付

- 学习笔记。
- 代码/配置。
- 单元和集成测试。
- 实验 manifest。
- 评测报告。
- 失败案例。
- ADR 更新。
- 下一阶段风险。

## 7. 推荐下一次 Codex 任务

“执行 Phase 0：迁移旧项目的风险、路由、检索、安全测试夹具；定义 AgentState/Action/Observation/ToolResult/TraceEvent v1；不要接 LangGraph、数据库或真实模型。”
