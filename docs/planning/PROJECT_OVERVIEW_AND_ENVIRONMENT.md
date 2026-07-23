# Metaware Counseling Agent 2.0 项目说明与环境指南

> 本文用较直观的方式解释项目为什么这样设计、各组件如何协作、需要哪些环境，以及 API 和 GPU 分别用在哪里。  
> 详细规划见：[PROJECT_MASTER_PLAN.md](./PROJECT_MASTER_PLAN.md)

## 1. 项目整体解释

Metaware Counseling Agent 2.0 不是“给大模型接一个知识库”的聊天机器人。它是一个有状态、能调用工具、能根据工具结果调整下一步、能暂停等待用户批准、能在失败后恢复的安全 Agent。

一次普通请求大致经过：

```text
输入校验
-> 风险识别
-> 明确用户目标
-> 规划下一步
-> 选择并调用工具
-> 读取 Observation
-> 判断是否需要重试/补充信息/继续检索
-> 生成有引用的回答或行动计划
-> 最终安全检查
```

如果检测到 R3 高风险，流程不会继续让 Agent 自由规划，而是立即进入确定性安全旁路。这种设计故意限制 Agent 的“自主性”，因为在涉及自伤、暴力、虐待和未成年人安全的场景中，可预测、可审计比自由发挥更重要。

## 2. 四个核心部分如何配合

### 2.1 Agent Runtime

Runtime 保存任务状态，决定当前处于澄清、规划、工具执行、等待批准、重新规划还是完成状态。LangGraph 用于 Checkpoint、Interrupt、Resume 和 Streaming；在使用 LangGraph 前先实现一个小型 Python Loop，目的是理解这些机制，而不是永久维护两套生产 Runtime。

### 2.2 工具和知识

LLM 不直接访问数据库、文件或外部服务。所有访问都经过工具：

- RAG 工具负责查资料和返回 citation。
- Memory 工具负责查询已授权记忆。
- Action Plan 工具负责创建和更新计划。
- Safety 工具负责风险评估和 grounding 检查。
- Human Review 工具负责创建待审核请求。

工具层统一负责 Schema、权限、超时、幂等和审计。

### 2.3 Memory

Memory 不是“把全部聊天记录塞进向量库”。系统先生成一条记忆候选，检查是否敏感、是否重复、是否值得保存，然后向用户展示准确的保存内容和期限。只有用户批准后才成为长期记忆。

### 2.4 后训练与评测

- SFT 教模型如何说、如何使用工具、如何遵守安全边界。
- DPO 优化自然度、边界感、可操作性和不过度拒绝。
- GRPO 只优化可以用程序验证的行为，例如正确工具、正确参数、正确状态、正确引用和故障恢复。
- 训练前后使用同一套冻结评测，证明提升来自训练，而不是 Prompt、工具或测试集变化。

## 3. 推荐运行形态

### 3.1 开发形态

```mermaid
flowchart LR
    DEV["Windows + WSL2/Linux 开发环境"] --> API["FastAPI"]
    API --> DB["PostgreSQL + pgvector"]
    API --> MOCK["Mock Model / Mock Tools"]
    API --> CLOUD["GPT/Gemini 可选"]
```

特点：

- 不需要 GPU 就能开发 API、数据库、Agent 状态机、权限、安全规则和测试。
- 默认使用 Mock Model/Mock Tools 保证测试确定性。
- 只有合成数据或 baseline 测试需要调用外部 API。

### 3.2 本地 GPU 形态

```mermaid
flowchart LR
    UI["Web Demo"] --> API["FastAPI + LangGraph"]
    API --> VLLM["vLLM 本地模型服务"]
    API --> DB["PostgreSQL + pgvector"]
    TRAIN["SFT/DPO/GRPO"] --> GPU["RTX 4090 24GB"]
    VLLM --> GPU
```

特点：

- 训练和 vLLM 服务都使用 4090，但不建议同时运行。
- 本地模型通过 OpenAI-compatible endpoint 接入产品。
- API 模型仅作可选基线或离线数据工厂，不是高风险路径的依赖。

### 3.3 混合形态

产品运行使用本地模型，离线数据生成和评测使用 GPT/Gemini。这样可以兼顾隐私、可控成本和 Teacher 模型质量。

## 4. 硬件环境

### 4.1 推荐配置

| 资源 | 最低可开发 | 推荐完整实验 |
| --- | --- | --- |
| CPU | 8 核 | 12-16 核 |
| RAM | 32GB | 64GB 或以上 |
| GPU | 无 GPU 可做工程开发 | RTX 4090 24GB |
| 磁盘 | 100GB 可用 | 300-500GB NVMe |
| 网络 | 安装依赖、API 调用 | 稳定网络和可控下载缓存 |

磁盘空间用于模型权重、量化副本、LoRA adapter、优化器状态、数据版本、向量索引和评测输出。模型与 checkpoint 不应提交到 Git。

### 4.2 4090 的现实边界

- 1.7B/4B：适合完整 SFT、DPO 和 GRPO 学习实验。
- 9B：适合 4-bit QLoRA SFT/DPO 和量化推理；GRPO 是否可行取决于 rollout 数、上下文、KV cache 和框架实现。
- 14B 及以上：可以尝试极保守 QLoRA，但不作为本项目的完成条件。
- 长上下文会显著增加 KV cache 和训练激活显存；即使模型官方支持很长上下文，也不代表 24GB GPU 应按最大长度运行。

## 5. 软件环境

### 5.1 操作系统

推荐顺序：

1. Ubuntu 22.04/24.04 LTS。
2. Windows 11 + WSL2 Ubuntu。
3. 原生 Windows 只用于 API、数据库和普通开发，不作为 vLLM/训练主环境。

原因是 CUDA、bitsandbytes、Flash Attention、TRL 和 vLLM 在 Linux 环境通常更容易形成一致的兼容矩阵。

### 5.2 Python 与基础工具

- Python 3.11。
- `uv` 或 Conda 负责环境；项目只选一种作为官方路径。
- Git、Docker、Docker Compose。
- NVIDIA Driver、CUDA 12.x 兼容的 PyTorch build。
- `nvidia-smi` 用于驱动和显存检查。

不要在系统 Python 中直接混装训练依赖。训练、服务和应用建议使用三个独立环境。

### 5.3 环境拆分

| 环境 | 用途 | 主要依赖 |
| --- | --- | --- |
| `metaware-app` | API、Agent、RAG、Memory、测试 | FastAPI、Pydantic、LangGraph、SQLAlchemy、psycopg |
| `metaware-train` | SFT、DPO、GRPO、数据处理 | PyTorch、Transformers、Datasets、PEFT、TRL、bitsandbytes |
| `metaware-serve` | 本地模型 API | vLLM 或 SGLang、OpenAI-compatible server |
| `metaware-data` | 合成数据工厂 | OpenAI SDK、Google GenAI SDK、Pydantic、去重工具 |

拆分的原因是 vLLM、训练框架和 Web 服务对 PyTorch/CUDA/依赖版本的要求可能不同。

### 5.4 基础服务

| 服务 | 是否必须 | 用途 |
| --- | --- | --- |
| PostgreSQL | 是 | 用户、会话、计划、记忆、审计、知识元数据 |
| pgvector | 是 | Dense Retrieval 和 Memory 向量检索 |
| Redis | MVP 否 | 缓存、队列、限流；出现真实并发后再引入 |
| Object Storage | 开发否 | 大文档、数据集和模型 artifact；本地可先用文件系统 |
| OpenTelemetry Collector | 完整版是 | 汇总 API/Graph/Tool trace |

## 6. API 用在什么地方

### 6.1 GPT API

推荐用于离线任务：

- 生成多样化场景、用户画像和多轮对话。
- 生成 Tool-use trajectory 初稿。
- 生成 DPO 的 chosen/rejected 候选。
- 对现有失败案例做对抗改写。
- 作为强模型 baseline。

不推荐：

- 作为 R3 高风险最终判断者。
- 直接接收真实、可识别的未成年人数据。
- 同时作为数据生成器和唯一审核者。

大量非实时生成可使用 Batch 类型接口，以降低成本并便于记录批次，但每个批次仍需保存输入版本、失败项和幂等控制。

### 6.2 Gemini API

推荐用于：

- 对 GPT 生成的数据做独立 Critic 或 Safety Judge。
- 生成另一种风格的场景，减少单一 Teacher 偏差。
- 进行困难负例、Prompt Injection 和边界场景扩展。
- 作为独立 API baseline。

GPT 和 Gemini 的角色应按批次轮换或交叉审核，避免固定的“生成模型—审核模型”组合形成系统性偏差。

### 6.3 本地模型 API

vLLM/SGLang 把本地模型暴露为 OpenAI-compatible API。应用只依赖统一的 `ModelProvider` 接口，因此本地模型、GPT、Gemini 可以在不改 Agent Graph 的情况下切换。

本地模型主要用于：

- 正式 Demo。
- 隐私优先的普通对话生成。
- Tool-use Agent 运行。
- 训练后模型评测。

### 6.4 Embedding 与 Rerank API

优先使用本地 embedding/reranker，避免把知识库和用户查询外发。外部 Embedding API 可以作为对照实验，但必须：

- 只发送公开知识或脱敏文本。
- 记录 provider、模型和向量版本。
- 更换 embedding 时重建索引。

### 6.5 不需要外部 API 的位置

- 风险硬规则与 R3 路由。
- Tool Schema、权限和参数校验。
- PostgreSQL/pgvector 检索执行。
- Memory 授权、删除、过期。
- Trace、审计、限流、超时、重试。
- JSON、引用、状态和 reward 自动验证。

## 7. GPU 用在什么地方

| 工作 | 是否需要 GPU | 说明 |
| --- | --- | --- |
| FastAPI、LangGraph、数据库 | 否 | CPU 足够 |
| 确定性安全规则和测试 | 否 | 必须保持可离线运行 |
| 文档解析、清洗、BM25 | 否 | CPU 即可 |
| 批量 Embedding | 可选 | GPU 加速；小语料 CPU 也能运行 |
| Reranker | 可选/推荐 | 大批评测时 GPU 更快 |
| Domain/Tool/Safety SFT | 是 | 4090，QLoRA |
| DPO | 是 | 4090，优先 1.7B/4B |
| GRPO | 是 | rollout 开销大，从小模型和短序列开始 |
| vLLM 本地推理 | 是 | 正式本地 Demo |
| API baseline | 本地不需要 | GPU 由云服务 provider 管理 |
| LLM Judge API | 本地不需要 | 仍要控制费用和隐私 |

训练和服务不要共用同一块 4090 同时运行。推荐使用显式的运行模式：

- `MODE=dev`：Mock Model，无 GPU。
- `MODE=api`：GPT/Gemini baseline，无本地 GPU。
- `MODE=local`：vLLM 占用 GPU。
- `MODE=train`：关闭 vLLM，训练进程独占 GPU。

## 8. 模型与显存策略

### 8.1 快速验证

- 模型：Qwen3-1.7B。
- 目标：验证数据、Chat Template、LoRA 保存加载、Tool JSON 和评测。
- 配置：序列 1024、batch 1-2、少量步骤。

### 8.2 主实验

- 模型：Qwen3-4B。
- 目标：完整 Domain/Tool/Safety SFT、DPO、可验证 GRPO。
- 配置：4-bit QLoRA、BF16 compute、gradient checkpointing、序列 2048 起。

### 8.3 最终展示候选

- 模型：Qwen3.5-9B。
- 目标：较好的中文表达和工具调用 Demo。
- 配置：4-bit QLoRA；推理时限制实际上下文和并发。
- 约束：如果 TRL/PEFT/vLLM 兼容性或 4090 显存不稳定，4B 模型仍然是合格的最终交付。

## 9. 环境变量与密钥

建议按职责分组，实际值只放在本地 `.env` 或 Secret Manager：

```dotenv
# Application
METAWARE_ENV=local
METAWARE_LOG_LEVEL=INFO
METAWARE_API_HOST=0.0.0.0
METAWARE_API_PORT=8000

# Database
METAWARE_DATABASE_URL=postgresql+psycopg://...

# Local model provider
METAWARE_MODEL_PROVIDER=local
METAWARE_LOCAL_MODEL_BASE_URL=http://127.0.0.1:8001/v1
METAWARE_LOCAL_MODEL_NAME=...

# Offline data factory only
OPENAI_API_KEY=...
GOOGLE_API_KEY=...

# Privacy and retention
METAWARE_TRACE_RETENTION_DAYS=...
METAWARE_MEMORY_DEFAULT_TTL_DAYS=...
```

要求：

- `.env`、token、数据库口令不得提交 Git。
- 日志不得打印环境变量或完整请求头。
- 数据工厂和运行时使用不同 API key 和预算。
- CI 只使用短期测试凭据或 Mock。
- Provider 报错信息在写日志前必须脱敏。

## 10. 数据库与存储说明

建议的核心表：

- `users`：最少身份信息和同意状态。
- `threads`、`messages`：会话和脱敏消息。
- `agent_runs`、`agent_events`：结构化 Trace。
- `tool_calls`：工具参数摘要、结果摘要、错误。
- `documents`、`chunks`、`embeddings`：知识库。
- `memory_candidates`、`memories`、`memory_versions`：候选、批准和版本。
- `action_plans`、`action_plan_items`：行动计划状态。
- `approval_requests`：人在回路。
- `audit_events`：权限、写入、删除和导出事件。

所有涉及用户内容的表都应有 `owner_id`、创建时间、更新时间、保留期和删除状态。向量不能脱离原记录单独长期存在。

## 11. 本地服务建议端口

| 服务 | 默认端口 |
| --- | ---: |
| FastAPI | 8000 |
| 本地 vLLM/SGLang | 8001 |
| PostgreSQL | 5432 |
| Redis（可选） | 6379 |
| Web Demo | 3000 或 8501 |
| OpenTelemetry Collector | 4317/4318 |

端口只是开发默认值，正式 Compose 中通过环境变量配置。

## 12. 推荐的搭建顺序

1. 建立 `metaware-app` 环境，只运行 FastAPI、Mock Model 和单元测试。
2. 启动 PostgreSQL/pgvector，完成迁移、owner 权限和删除测试。
3. 实现 minimal Agent Loop 和 Mock Tools。
4. 迁移 LangGraph，加入 Checkpoint、Interrupt、Resume。
5. 完成 RAG、Memory、Plan 和 Safety 工具。
6. 建立完整离线评测，不接真实模型也能跑。
7. 建立 `metaware-train`，先用 1.7B 做 20-step smoke test。
8. 完成 4B SFT/DPO/GRPO 主实验。
9. 建立 `metaware-serve`，用 vLLM 接入本地模型。
10. 最后接入 GPT/Gemini 数据工厂和 API baseline。

## 13. API 成本与数据策略

- 每个生成任务设置 token、样本数和预算上限。
- 大批量生成优先异步 Batch，失败项按 `sample_id` 重试，避免整批重复计费。
- 先用小批 50-100 条验证 Prompt 和 Schema，再扩大。
- API 输出必须先通过 JSON Schema 和确定性规则，再进入 LLM Critic。
- 高风险数据至少进行分层人工抽检。
- 所有 API 数据记录 provider/model/prompt version；不要只保存最终文本。

## 14. 安全与隐私底线

- 开发和训练默认使用合成数据。
- 真实用户数据不得进入外部 API，除非有明确同意、脱敏和单独合规评审。
- 不保存隐藏思维链。
- R3 判断不能依赖网络或外部 API 才能完成。
- 长期记忆必须由用户确认。
- 删除必须覆盖主记录、向量、缓存和派生摘要。
- 工具默认拒绝，按最小权限开放。
- 项目对外展示必须持续保留“非医疗、非诊断、非紧急服务”声明。

## 15. 环境验收清单

### 无 GPU 开发环境

- [ ] Python 3.11 环境可创建并锁定依赖。
- [ ] FastAPI 健康检查和测试通过。
- [ ] PostgreSQL + pgvector 可连接。
- [ ] 数据库迁移可前进和回滚。
- [ ] Mock Model/Tools 能运行完整 Agent 测试。
- [ ] 日志和 Trace 不暴露原始敏感数据。

### GPU 训练环境

- [ ] `nvidia-smi` 识别 RTX 4090 24GB。
- [ ] PyTorch CUDA 与 BF16 可用。
- [ ] Qwen tokenizer/chat template 测试通过。
- [ ] 20-step LoRA/QLoRA smoke test 成功。
- [ ] Adapter 能保存、重新加载并完成固定评测。
- [ ] 记录峰值显存、速度、loss/reward 和版本。

### GPU 推理环境

- [ ] vLLM/SGLang 能启动 OpenAI-compatible endpoint。
- [ ] Tool call parser 和关闭/处理 thinking 输出的策略已验证。
- [ ] P50/P95、TTFT、TPS 和峰值显存有真实数据。
- [ ] 本地模型与 API baseline 能通过同一个 Provider 接口切换。

## 16. 最终建议

第一步不要直接训练 9B 模型，也不要先搭复杂 UI。最有价值的入口是：复用旧项目的 Schema、风险规则、Trace 和测试资产，先完成一个有 20+ 确定性轨迹测试的 minimal Agent Loop。这样后续接 LangGraph、RAG、Memory、后训练和 GPU 时，每一项都能与明确的基线比较。
