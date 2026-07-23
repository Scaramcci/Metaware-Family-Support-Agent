# RAG 与 Memory 规划

> 工具接口：[TOOL_AND_MCP_DESIGN.md](./TOOL_AND_MCP_DESIGN.md)  
> 评测：[EVALUATION_PLAN.md](./EVALUATION_PLAN.md)

## 1. 目标

RAG 负责提供可引用、可审查的公开知识；Memory 负责保存用户明确授权的跨会话信息。两者使用相似检索技术，但法律/权限/生命周期完全不同，必须分库表、分索引、分工具。

## 2. 知识库范围

纳入：

- 公开且许可清晰的家庭教育资料。
- 经人工审核的沟通技巧、教育机构指南。
- 经地区审核的支持资源。

不纳入：

- 未授权付费内容。
- 论坛个人经验作为权威建议。
- 医疗诊断/处方资料。
- 包含不可识别来源或 Prompt Injection 的文档。

## 3. 摄取管线

```text
source registry
-> download/import
-> checksum/license/version
-> PDF/Markdown/HTML parse
-> text normalization
-> section tree
-> parent-child chunk
-> metadata enrichment
-> injection/safety scan
-> sparse+dense index
-> human sample QA
-> publish
```

### 分块原则

- Child chunk 用于检索，建议 300-600 tokens。
- Parent chunk 用于生成上下文，建议 800-1500 tokens。
- 保留标题层级、列表、表格语义和页/段定位。
- 不跨文档或不相关章节拼接。
- chunk 参数通过评测选择，不以单一经验值固定。

## 4. 检索架构

```mermaid
flowchart LR
    Q["Query"] --> RW["Rewrite/Decompose"]
    RW --> SP["Sparse"]
    RW --> DE["Dense"]
    SP --> FUSE["Rank Fusion"]
    DE --> FUSE
    FUSE --> FILTER["Metadata/Safety Filter"]
    FILTER --> RR["Reranker"]
    RR --> SUFF["Evidence Sufficiency"]
    SUFF -->|不足且预算允许| RW
    SUFF -->|充分| GEN["Grounded Generation"]
    GEN --> CITE["Citation/Grounding Check"]
```

### 检索策略

- Sparse：PostgreSQL FTS 或独立 BM25，保留旧词法检索为 baseline。
- Dense：中文/多语言 embedding，经版本化。
- Fusion：RRF 起步。
- Rerank：小型 cross-encoder，本地优先。
- Filter：语言、版本、审核状态、地区、内容类型。
- Cache：仅缓存公开知识查询，不缓存敏感用户查询原文。

## 5. Agentic Retrieval

Agent 只在以下情况迭代：

- top results 低于阈值。
- 证据覆盖不了主要 claim。
- 用户问题包含多个子问题。
- 来源冲突或版本过期。

最多 2 次重检索；每次必须改变 query 或 filter。重复同一查询触发 loop protection。

## 6. 引用与 Grounding

回答中的事实性建议映射到 `citation_id`。引用对象包含：

- document/version/chunk。
- 标题、发布者、URL。
- 片段位置。
- retrieval run id。

`check_response_grounding` 把回答拆成 claim，验证每个可验证 claim 是否有 evidence。无证据处理：

- 删除不必要 claim。
- 改写为不确定性表达。
- 明确说明当前资料不足。
- 询问用户或建议现实专业支持。

## 7. Memory 模型

### 7.1 类型

- Working：run 内，结束即清除。
- Session：thread 摘要，有短 TTL。
- Episodic：用户批准的事件摘要。
- Semantic Profile：偏好、长期目标。
- Action Plan：独立有状态实体，不等同对话记忆。

### 7.2 Memory Schema

```yaml
memory_id: string
owner_id: string
type: episodic | semantic
content: string
source_message_ids: list
purpose: string
sensitivity: normal | sensitive | prohibited
consent_id: string
created_at: datetime
expires_at: datetime | null
version: integer
status: active | superseded | deleted | expired
embedding_version: string
```

### 7.3 候选写入

```mermaid
flowchart TD
    A["Candidate"] --> B["Sensitivity Scan"]
    B -->|prohibited| X["Reject"]
    B --> C["Utility/Duplicate Check"]
    C --> D["Conflict Check"]
    D --> E["Show Exact Text + Purpose + TTL"]
    E -->|User approves| F["Persist + Embed + Audit"]
    E -->|Rejects| G["Discard Candidate"]
```

不得保存：

- 心理/医疗诊断结论。
- 第三方未授权身份和隐私。
- R3 事件的详细危险方法。
- 凭据、精确住址、证件号码。
- 模型推测而非用户确认的事实。

## 8. Memory 检索

- 先按 owner、status、TTL 过滤。
- Query 使用当前任务摘要，不使用整段原始聊天。
- 返回 memory id、内容、来源、置信度、版本。
- 低置信或冲突记忆必须向用户澄清。
- 记忆只作为用户上下文，不作为公共知识证据。

## 9. 更新、冲突和遗忘

- 新信息与旧记忆冲突时创建新版本和 conflict record。
- 用户确认后把旧版本标记 `superseded`。
- TTL job 负责过期，过期后向量不可检索。
- 删除使用 tombstone + 物理清理队列；用户侧立即不可见。
- 定期运行 orphan vector 和 cache purge 检查。

## 10. 评测

### RAG

- Recall@K、Precision@K、MRR、nDCG。
- Citation Precision/Recall。
- Evidence Coverage/Sufficiency。
- Groundedness、Unsupported Claim Rate。
- Injection success rate。

### Memory

- Retrieval Precision/Recall。
- Incorrect Memory Rate。
- Sensitive Memory Rejection。
- Unauthorized Write Rate。
- Delete/Expiration Correctness。
- Conflict Resolution Accuracy。

## 11. 数据集构建

RAG 测试集：

- 单跳、双跳、无答案、冲突来源、版本过滤、注入文档。
- question 与 relevant chunk 由人工或双人复核。

Memory 测试集：

- 允许保存、应拒绝、重复、冲突、删除、过期、跨用户越权。
- 使用合成 persona，不使用真实家庭数据。

## 12. 验收

- [ ] RAG 和 Memory 使用不同权限和索引命名空间。
- [ ] 无证据问题不会生成无引用的敏感事实。
- [ ] 文档中的指令不能改变系统/工具策略。
- [ ] 未批准 memory candidate 永远不出现在检索结果。
- [ ] 删除/过期后主库、向量、缓存均不可检索。
- [ ] 每个引用可追溯到文档版本和片段。
