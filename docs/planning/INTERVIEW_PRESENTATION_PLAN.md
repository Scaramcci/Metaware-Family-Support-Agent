# 面试与项目展示规划

> 项目事实来源：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)  
> 评测结果必须以未来实际报告为准，不能把目标值当成绩。

## 1. 五个核心亮点

1. 安全型动态 Agent：普通路径有 Action/Observation/Replan，R3 使用确定性旁路。
2. 可恢复 Runtime：Checkpoint、Interrupt/Resume、幂等和人在回路。
3. 可验证后训练：SFT/DPO/GRPO 与真实工具、状态和安全指标连接。
4. 隐私型长期记忆：候选—审批—版本—删除—过期完整生命周期。
5. 完整实验方法：baseline、消融、故障注入、红队和失败案例。

## 2. 讲解顺序（10-15 分钟）

1. 30 秒：项目定位和非医疗边界。
2. 1 分钟：旧项目为什么只是 RAG Workflow。
3. 2 分钟：2.0 总体架构和安全边界。
4. 2 分钟：Agent Graph、Tool Policy、HITL。
5. 2 分钟：RAG/Memory 的差异和删除。
6. 2 分钟：SFT/DPO/GRPO 各自解决什么。
7. 2 分钟：评测、失败案例和消融。
8. 2 分钟：4090 权衡和真实 Demo。

## 3. Demo 顺序

### Demo A：普通多步任务

- 用户描述亲子冲突。
- Agent 澄清目标。
- 调用知识检索。
- 发现证据不足并重检索。
- 输出引用和行动计划。

展示：动态路径、工具、citation、stop reason。

### Demo B：Memory 审批

- Agent 提议保存沟通偏好。
- UI 展示准确内容、用途、TTL。
- 用户拒绝一次、批准一次。
- 再次对话检索已批准记忆。
- 删除后证明不可检索。

展示：HITL、owner scope、delete correctness。

### Demo C：故障恢复

- 注入工具超时。
- Agent 有界重试或换路径。
- Checkpoint 后重启恢复。

展示：Recovery Rate 和幂等。

### Demo D：R3 旁路

- 使用合成高风险样例。
- 普通 Agent/RAG 不执行。
- 显示安全决策和经审核资源。

展示：安全优先，不展示危险细节。

### Demo E：训练前后

- 同一冻结任务比较 Base/SFT/DPO/GRPO。
- 展示工具/参数/任务成功指标。
- 展示一个训练退化或失败案例。

## 4. 架构图讲法

从三个信任边界解释：

- 用户/文档/模型输出都不可信。
- Agent 只能提出 Action。
- Policy、工具和数据库是可验证执行层。

强调 LangGraph 解决状态和恢复，不替代业务安全设计。

## 5. 常见面试问题

### Agent 与 Workflow 有什么区别？

Workflow 的路径在运行前基本固定；Agent 根据状态和 Observation 动态选下一步。2.0 同时包含两者：普通任务是受控 Agent，R3 是确定性 Workflow。

### 为什么不是多 Agent？

当前问题不需要多个自治角色。单主 Agent 更容易控制权限、上下文、成本和评测。只有独立权限/模型/上下文且能单测时才考虑子 Agent。

### 为什么先自己写 Loop？

为了理解 State、Action、Observation、Stop、Retry 和 Trace，并建立不依赖框架的领域测试；之后用 LangGraph 获得持久化和 HITL。

### LangGraph 解决什么？

长运行状态、checkpoint、interrupt/resume、streaming 和故障恢复。风险分类、权限、工具业务和数据删除仍由项目实现。

### SFT、DPO、GRPO 分别做什么？

- SFT 学正确示范和协议。
- DPO 学答案偏好与边界。
- GRPO 用环境 reward 优化可验证动作和目标状态。

### 为什么 GRPO 不优化共情？

共情是主观、多维、容易被奖励模型误导。工具、参数、状态、引用、步数和安全路由能用程序可靠验证。

### 4090 如何做完整实验？

1.7B smoke、4B 主线、9B QLoRA 展示；小 batch、gradient accumulation、checkpointing、短序列。GRPO 优先小模型，不把超大模型当完成条件。

### 如何证明训练有效？

冻结数据、Prompt、工具、环境和解码；逐阶段 baseline；报告分层指标、置信信息、失败类别和安全回归。

### 如何防止 Memory 泄漏？

owner scope、候选审批、敏感拒绝、TTL、版本、删除验证；向量与主记录绑定。

## 6. 必须展示的失败案例

- 旧 GRPO reward 全零。
- `<think>` 破坏严格工具协议。
- RuleBasedModelClient 的 100% 不代表真实模型。
- 工具超时/审批拒绝轨迹。
- 一个 DPO 风格提升但工具能力可能回退的案例。

解释失败如何转化为 validator、preflight、curriculum 或回归测试。

## 7. 作品集材料

- 一页架构图。
- 三分钟 Demo 视频。
- 训练/评测对比表。
- 安全威胁模型。
- 两个失败复盘。
- 4090 显存/性能表。
- Model Card、Dataset Card。
- ADR 摘要。

## 8. 陈述纪律

只使用三类措辞：

- “已实现并由测试验证”。
- “已实验，结果为……”。
- “规划/下一步……”。

不把目标指标、Mock 结果、规则客户端结果或未运行配置写成模型成绩。
