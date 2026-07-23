# 推荐仓库结构

> 路线图：[IMPLEMENTATION_ROADMAP.md](./IMPLEMENTATION_ROADMAP.md)

## 1. 目录

```text
Metaware-Family-Support-Agent/
├── apps/
│   ├── api/                         # FastAPI 入口和路由
│   └── web/                         # 轻量 Demo UI
├── src/metaware/
│   ├── agent/
│   │   ├── state.py
│   │   ├── actions.py
│   │   ├── minimal_runtime.py
│   │   ├── graph.py
│   │   └── nodes/
│   ├── safety/
│   │   ├── risk_rules.py
│   │   ├── risk_classifier.py
│   │   ├── risk_fusion.py
│   │   ├── tool_policy.py
│   │   └── output_guard.py
│   ├── tools/
│   │   ├── registry.py
│   │   ├── protocols.py
│   │   └── executors/
│   ├── rag/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── reranking/
│   │   └── grounding/
│   ├── memory/
│   ├── plans/
│   ├── models/
│   ├── observability/
│   ├── db/
│   └── common/
├── training/
│   ├── sft/
│   ├── dpo/
│   ├── grpo/
│   ├── configs/
│   └── common/
├── data_factory/
│   ├── schemas/
│   ├── generators/
│   ├── environments/
│   ├── validators/
│   ├── reviewers/
│   └── release/
├── evals/
│   ├── agent/
│   ├── safety/
│   ├── rag/
│   ├── memory/
│   ├── model/
│   ├── performance/
│   └── reports/
├── tests/
│   ├── unit/
│   ├── contract/
│   ├── integration/
│   ├── safety/
│   ├── fault_injection/
│   └── fixtures/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── eval/
│   └── cards/
├── migrations/
├── configs/
│   ├── app/
│   ├── model/
│   ├── tools/
│   └── eval/
├── scripts/
├── docs/
│   ├── planning/
│   ├── adr/
│   ├── api/
│   ├── safety/
│   └── reports/
├── deploy/
│   ├── docker/
│   └── compose/
├── pyproject.toml
└── README.md
```

## 2. 模块边界

### `apps/`

只负责进程入口、HTTP、依赖注入和 UI。业务规则不能写在 route。

### `src/metaware/`

唯一产品业务 package。模块通过领域接口协作：

- `agent` 不直接执行 SQL。
- `tools` 不导入 UI。
- `safety` 不依赖外部 API 才能完成 R3。
- `models` 不决定工具权限。
- `observability` 不保存隐藏 CoT。

### `training/`

只负责模型训练和 artifact。可导入共享数据 Schema 包，但产品运行时不得导入训练器。

### `data_factory/`

只处理合成数据、审核和 release。使用单独 API key/配置。

### `evals/`

可以调用产品公开接口或领域接口，但不得修改产品逻辑以适配评分。

## 3. 产品、训练、实验隔离

```mermaid
flowchart LR
    DF["data_factory"] --> DS["Versioned Dataset"]
    DS --> TR["training"]
    TR --> ART["Model Artifact"]
    ART --> MP["Model Provider"]
    MP --> PROD["src/metaware"]
    EV["evals"] --> PROD
    EV --> MP
```

连接点只有：

- 版本化 Dataset。
- Model artifact manifest。
- Model Provider API。
- 评测结果。

## 4. 配置设计

优先级：

```text
代码默认值 < YAML profile < 环境变量 < CLI 显式参数
```

配置类别：

- app：端口、日志、保留期。
- database：连接和 pool。
- model：provider、model、sampling、endpoint。
- tool：timeout、retry、permission。
- agent：max steps、budget。
- safety：threshold、policy version。
- training：不可与 app 配置混用。

密钥只来自环境/Secret Manager，不进入 YAML。

## 5. 测试结构

| 目录 | 范围 |
| --- | --- |
| unit | 单函数/类，无外部服务 |
| contract | API、Tool、Provider、Event Schema |
| integration | API+DB、Graph+Tools |
| safety | R3、权限、注入、隐私 |
| fault_injection | timeout、crash、conflict、resume |
| fixtures | 合成、版本化、无真实 PII |

标记：

- `@pytest.mark.gpu`
- `@pytest.mark.network`
- `@pytest.mark.slow`
- `@pytest.mark.safety`

默认 PR 测试不需要网络/GPU。

## 6. 数据目录

- `raw/`：只读原始来源和 manifest。
- `interim/`：解析/清洗中间产物。
- `processed/`：训练/索引输入。
- `eval/`：受控测试集。
- `cards/`：Dataset Card、leakage、QA。

大文件使用对象存储或 artifact registry；Git 只保留样例、manifest 和小型 fixture。

## 7. 报告目录

```text
docs/reports/
├── baselines/
├── training/
├── ablations/
├── safety/
├── performance/
└── incidents/
```

报告文件名包含 run id，不用 `final_final_v2`。

## 8. 依赖管理

建议 workspace/optional groups：

- `app`
- `dev`
- `train`
- `serve`
- `data`

训练和服务可分别维护 lock/container，避免 vLLM 与 TRL 依赖冲突。

## 9. 命名约定

- 风险：`unknown/low/medium/high`，展示映射 R0-R3。
- Graph node：动词短语，如 `risk_gate`。
- 工具：snake_case，如 `search_knowledge`。
- 事件：过去式，如 `tool_call_completed`。
- Schema：显式 `schema_version`。
- ID：带类型前缀，如 `run_`、`mem_`、`plan_`。

## 10. 禁止项

- 不创建空 package 只为“目录完整”。
- 不在 `scripts/` 复制产品业务逻辑。
- 不把 notebook 作为唯一实验记录。
- 不把模型/checkpoint/真实 `.env` 提交 Git。
- 不让 `original_code/` 进入 package discovery。

## 11. 分阶段创建

Phase 0-1 只创建实际使用的 `src/metaware/agent`、`safety`、`tools`、`tests`。其他目录在对应阶段开始时创建，避免大量占位源码。
