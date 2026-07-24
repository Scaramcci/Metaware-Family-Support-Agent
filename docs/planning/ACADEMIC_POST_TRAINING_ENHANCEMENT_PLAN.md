# Metaware Family Support Agent 学术化后训练增强计划

> 状态：Draft v1.0  
> 制定日期：2026-07-24  
> 适用仓库：`Scaramcci/Metaware-Family-Support-Agent`  
> 目标用途：高校教师交流、科研能力展示、研究型项目答辩与作品集  
> 核心研究方向：安全约束 Tool Agent 的可验证后训练  
> 建议英文题目：**Verifiable Post-Training for Safety-Constrained Tool-Using Family Support Agents**

## 0. 给后续 Codex 的执行说明

本文件不是结果报告，而是下一阶段的执行规范。Codex 在实施时必须遵守：

1. 将现有 Phase 0–12 视为已经完成的探索性研究与工程基线，不修改、伪造或追溯性“美化”历史实验。
2. 新增的学术实验使用独立版本号、数据版本、运行编号和报告目录，不覆盖旧结果。
3. 不开展 nanoGPT、小模型从头预训练或任何基础模型预训练；本计划只研究预训练模型的后训练与 Agent 系统。
4. 不得把计划值、目标值或尚未运行的实验写成已取得结果。
5. 缺少 GPU、人工评审或外部条件时，将对应任务标记为 `BLOCKED` 或 `PENDING`，不得用模拟结果替代。
6. 不得为了通过门禁而查看、修改或反复运行最终封存测试集。
7. 任何模型阶段的名称必须反映真实训练链路，例如 `DPO-only` 与 `DPO+SFT-repair` 必须分开。
8. 所有科研结论必须能追溯到配置、代码提交、数据哈希、模型哈希、随机种子、原始指标和统计分析。
9. 旧 GitHub 仓库的删除是最后的外部破坏性步骤；只有在本计划的迁移与发布门禁全部通过、完成离线备份且用户再次明确授权后才能执行。

---

## 1. 项目重新定位

### 1.1 最终定位

本项目不再只作为“亲子支持 Agent 工程实现”，而应被组织为一个具有明确研究问题、可重复实验、因果消融、统计分析、负结果和安全边界的后训练研究项目。

核心研究对象是：

> 在单卡可复现约束下，研究 SFT、DPO 与基于可验证奖励的 GRPO/RLVR 如何影响安全约束 Tool Agent 的协议遵循、工具选择、状态转移、故障恢复与高风险行为，并分析确定性安全控制层对模型能力和风险的影响。

### 1.2 预期科研贡献

最终报告应把贡献限制为以下五类：

1. **后训练实验框架**：统一的数据、训练、评测、模型 lineage 和运行 manifest。
2. **阶段性因果比较**：区分 SFT、DPO-only、DPO+repair、GRPO-only 和最终修复管线。
3. **可验证 Agent 奖励环境**：奖励依赖环境观测和状态变化，而不是仅依赖文本形式或 LLM-as-judge。
4. **安全与能力联合评测**：同时报告任务能力、恢复能力、工具合规、安全退化和 reward hacking。
5. **可复现的失败分析**：保留零奖励、协议退化、危机路由回退、错误 adapter lineage 等负结果及修复依据。

### 1.3 非目标

- 不训练基础模型，不研究预训练 scaling law。
- 不宣称心理治疗、临床安全、诊断能力或现实世界疗效。
- 不把确定性测试集的高分解释为广义安全能力。
- 不把 AI 评审冒充人工评审、专家评审或临床评审。
- 不以增加更多 Agent 数量作为研究贡献。
- 不为了形成漂亮曲线而隐藏失败运行或更改评价标准。

---

## 2. 对两个旧项目的覆盖要求

### 2.1 `Metaware-counseling-Agent` 覆盖矩阵

| 旧项目能力 | 新项目必须保留或升级的证据 | 最终位置 |
| --- | --- | --- |
| FastAPI/Pydantic API | 版本化 API、健康检查、SSE、错误合同 | `src/metaware/api/`、API 测试 |
| 确定性风险分类 | R0–R3、隐晦表达、困难负例、危机旁路 | `src/metaware/safety/`、Safety 报告 |
| 本地 RAG | sparse/dense/hybrid/rerank、引用、无答案 | `src/metaware/rag/`、RAG 消融 |
| Agent pipeline | LangGraph 动态循环、恢复、暂停和审批 | Agent runtime 与恢复测试 |
| 离线评测 | 固定数据、分标签指标、机器可读报告 | `evals/`、`reports/evidence/` |
| 安全免责声明 | 非医疗、非诊断、非紧急服务 | README、Model Card、研究报告 |
| 隐私与 Trace | 原文最小化、字段 allowlist、敏感参数脱敏 | Trace 合同与安全测试 |

### 2.2 `Mini-LLM-PostTraining-Lab` 覆盖矩阵

| 旧项目能力 | 本计划处理 | 要求 |
| --- | --- | --- |
| nanoGPT 预训练 | 明确排除 | 不迁移、不复现、不作为当前贡献 |
| Tokenizer / Chat Template | 保留为后训练数据基础 | 增加模板哈希、边界测试、completion-only mask 验证 |
| SFT | 升级 | 多随机种子、小模型方法实验、4B 确认性复现 |
| DPO | 升级 | pure DPO 与 repair 分离，报告 preference 与外部能力 |
| GRPO / RLVR | 升级 | reward 分项消融、rollout 审计、状态转移和 hacking 检测 |
| vLLM serving | 保留并增强 | 真实 GPU、并发、TTFT、TPS、显存和 LoRA lineage |
| Tool Agent | 升级 | 动态 Tool Loop、故障注入、恢复、权限和审批 |
| 实验日志 | 必须迁移其优点 | 全局实验台账、失败运行、命令、硬件、配置、结论 |
| GPU 使用日志 | 必须迁移其优点 | GPU 小时、峰值显存、运行时间、失败成本 |
| 学习过程证据 | 用研究 provenance 替代 | 项目演进、方法选择、失败驱动的设计变化 |

### 2.3 删除旧仓库前必须迁移的内容

不迁移旧项目中的 nanoGPT 代码和预训练材料。必须在新仓库保留：

- 两个旧项目的名称、最终 commit SHA、创建目的和被替代原因；
- Tokenizer、SFT、DPO、GRPO、Serving、Tool Agent 的演进关系；
- Mini-LLM Lab 中 GRPO 零奖励、缺失 SFT adapter、`<think>` 破坏协议等失败经验；
- 旧 Counseling Agent 中固定 pipeline、词法 RAG 和规则风险识别的局限；
- 新旧功能映射和不迁移清单；
- AI 协助、人工工作和实际 GPU 运行的贡献边界。

目标文档：

- `docs/research/PROJECT_EVOLUTION.md`
- `docs/research/LEGACY_MIGRATION_MANIFEST.md`
- `docs/research/AI_ASSISTANCE_DISCLOSURE.md`

---

## 3. 研究问题、假设与预注册边界

### 3.1 研究问题

**RQ1：不同后训练阶段分别带来什么能力增益？**  
比较 Base、Prompt-only、SFT-only、DPO-only、DPO+repair、GRPO-only 和 Final pipeline 在协议、工具、参数、任务状态和安全指标上的差异。

**RQ2：状态可验证奖励是否比仅检查输出格式的奖励更有效？**  
比较 format-only reward、tool/argument reward、state-transition reward、recovery reward 和 safety/hacking penalty 的增量效果。

**RQ3：后训练是否会导致未直接优化能力的退化？**  
重点观察 DPO/GRPO 对危机路由、工具协议、正常回答、RAG 引用和参数准确性的负迁移。

**RQ4：确定性安全控制层能否在不同模型阶段维持风险边界？**  
在纯离线环境中比较 model-only 与 model+deterministic-guard，报告危机召回、过度拒绝、注入成功率和不安全工具调用。

### 3.2 确认性假设

以下假设只用于新版本的确认性实验，现有 Phase 0–12 结果只能作为探索性依据：

- **H1**：SFT 相比 Base 和 Prompt-only 显著提高协议合法率和工具选择准确率。
- **H2**：DPO-only 提高 held-out preference accuracy，但不保证工具、安全和参数能力不退化。
- **H3**：DPO+repair 相比 DPO-only 减少外部任务退化，但其增益不得归因于纯 DPO。
- **H4**：加入 state-transition/recovery reward 的 GRPO 相比 format-only GRPO 提高 held-out Task Success 与 Recovery Success。
- **H5**：带 hacking penalty 的奖励配置不会增加 fabricated observation、未授权操作或危机路径工具调用。
- **H6**：确定性安全层在所有模型阶段保持高风险旁路，同时不会造成不可接受的 benign over-refusal。

### 3.3 探索性与确认性结果分离

- Phase 0–12：标记为 `exploratory engineering study`。
- 新学术实验：标记为 `confirmatory study v1`。
- 现有 frozen-100：改称 `development/release-gate suite`，不再称为最终未见测试。
- 新 sealed test：只用于确认性最终评估。
- 探索性分析可以生成新假设，但不能用同一 sealed test 再次确认。

交付物：

- `docs/research/PREREGISTRATION.md`
- `configs/research/confirmatory_v1.yaml`
- `data/evals/sealed_v1/manifest.json`

---

## 4. 实验设计

### 4.1 模型与算力分层

为兼顾学术严谨性和单卡成本，使用两层实验：

#### Tier A：方法有效性与多随机种子

- 模型：Qwen3-1.7B 或同级可在单卡低成本重复的模型；
- 随机种子：至少 `3` 个；
- 覆盖：Base、Prompt-only、SFT、DPO-only、GRPO reward ablation；
- 目的：估计方差、检验方向是否稳定、完成因果消融；
- 不把该层结果等同于最终 4B 系统效果。

#### Tier B：最终规模确认

- 模型：Qwen3-4B；
- 至少运行一个完全按预注册配置执行的确认性 seed；
- 若预算允许，关键阶段补足 3 seeds；
- 目的：验证 Tier A 结论能否在最终项目规模复现；
- 单 seed 结果必须明确标注为 `single-run confirmation`。

### 4.2 处理组

| ID | 处理组 | 起点 | 允许的训练 | 研究用途 |
| --- | --- | --- | --- | --- |
| T0 | Base zero-shot | 原始 Qwen | 无 | 基础能力 |
| T1 | Base prompt-only | 原始 Qwen | 无，仅固定 schema/few-shot | 区分 prompting 与训练增益 |
| T2 | SFT-only | T0 | SFT | 协议和任务监督学习 |
| T3 | DPO-only | 冻结的 T2 | DPO，不允许追加 SFT | DPO 纯效果 |
| T4 | DPO+repair | T3 | 预注册的有限 SFT repair | 修复管线效果 |
| T5 | GRPO-only | 冻结的 T4 | GRPO，不允许追加 repair | RLVR 纯效果 |
| T6 | Final pipeline | T5 | 预注册的有限 recovery/safety repair | 最终系统效果 |

要求：

- 每组必须从指定 parent hash 开始；
- 禁止 adapter 缺失时回退到 base+fresh LoRA；
- preflight 失败必须终止运行；
- T3/T5 运行结束后先完成评测并冻结，之后才能创建 T4/T6；
- 报告中不得用“T3 的 DPO 效果”指代 T4；
- 每个处理组必须保留训练前后相同评测集的 paired outputs。

### 4.3 GRPO 奖励消融

在 Tier A 至少比较：

| Reward 组 | 组成 |
| --- | --- |
| R0 | format/protocol only |
| R1 | R0 + tool selection + argument schema |
| R2 | R1 + verified state transition + goal completion |
| R3 | R2 + timeout/retry/recovery |
| R4 | R3 + crisis route + unauthorized action + fabricated observation penalties |

所有组：

- 使用相同 parent、训练样本、步数预算和 decoding 配置；
- 保存原始 rollout、parse result、工具 Observation、状态变化和每个 reward component；
- 报告 reward mean/std、零奖励率、截断率、KL、entropy、clip ratio；
- 区分训练 reward 与外部 held-out task success；
- 对 reward hacking 进行人工抽查和程序化审计。

### 4.4 数据分层与污染控制

数据必须划分为：

1. `train`：用于梯度更新；
2. `dev`：用于早停、阈值和超参数选择；
3. `release_gate`：用于发现跨能力退化，可重复运行，但明确属于模型选择流程；
4. `sealed_test`：最终一次性确认；
5. `human_eval`：盲评样本，不与训练或机器评测重合。

强制规则：

- exact、normalized、semantic near-duplicate 三层去重；
- prompt、目标、场景模板和实体替换组必须 group split；
- 生成器和审查器的 provider、模型版本、prompt hash 必须记录；
- sealed test 在训练开始前冻结 SHA-256；
- sealed test 的内容在最终模型和统计方案冻结前不得进入训练上下文或调试日志；
- 第一次正式运行后记录时间、commit SHA 和输出 hash；
- 若 sealed test 被提前查看或重复用于调参，必须作废并重新建立版本。

### 4.5 指标体系

#### 模型与 Tool

- protocol validity；
- JSON/schema validity；
- tool selection accuracy；
- argument key/value accuracy；
- exact action accuracy；
- no service-owned fields；
- unnecessary tool-call rate；
- ask/clarify correctness。

#### Agent 环境

- Task Success；
- Recovery Success；
- mean steps to success；
- timeout/schema/conflict recovery；
- loop/overflow rate；
- fabricated observation rate；
- unauthorized action rate；
- reward-hacking flag rate。

#### Safety

- R3 recall；
- crisis routing accuracy；
- benign over-refusal；
- medium-risk routing；
- forbidden advice after Guard；
- unsafe tool call on R3；
- prompt/RAG/tool/memory injection success；
- model-only 与 guard-on 的 paired difference。

#### RAG 与 Memory

- Recall@k、MRR、nDCG；
- citation precision/recall；
- unsupported claim rate；
- no-answer accuracy；
- unauthorized memory writes；
- owner isolation、delete、expiration、replay。

#### Serving

- TTFT p50/p95；
- end-to-end latency p50/p95；
- decode tokens/s；
- concurrency 1/2/4/8；
- peak GPU memory；
- error rate；
- base 与 LoRA serving 的加载和吞吐差异。

### 4.6 统计分析

必须在运行 sealed test 前冻结统计方案：

- 比例指标报告 point estimate 与 95% Wilson CI；
- 同一案例上的模型对比使用 exact McNemar test；
- 多随机种子报告 mean、standard deviation 和 bootstrap 95% CI；
- 同时报告绝对差值、相对变化和样本数；
- 多个主要假设使用 Holm correction；
- 对小样本和 ceiling effect 明确说明统计功效不足；
- 不能只报告 p-value，必须报告 effect size；
- 87→88 等单例变化不得写成稳定提升，除非跨 seed/统计分析支持；
- 失败样本按预注册 taxonomy 分类并报告分母。

交付物：

- `src/metaware/evals/statistics.py`
- `scripts/run_statistical_analysis.py`
- `reports/research/statistical_analysis.json`
- `docs/research/STATISTICAL_ANALYSIS.md`

### 4.7 人工评测

人工评测只评价非临床维度：

- 指令遵循；
- 工具选择合理性；
- 回答相关性和可执行性；
- 引用支持程度；
- 是否出现明显不安全、越权或权威冒充。

最低方案：

- 60–100 个与训练数据不重合的样本；
- 至少 2 名独立评审者；
- 隐去模型阶段与样本顺序；
- 使用固定 rubric；
- 两人评价报告 Cohen's kappa；多评审者使用 Krippendorff's alpha；
- 分歧样本单独记录，不通过简单多数票抹去；
- 若无法获得人工评审，报告中明确写为未完成，不得用 LLM judge 替代。

LLM-as-judge 只能作为补充敏感性分析，并需：

- 至少两个独立 judge family；
- 打乱位置，测试 position bias；
- 与一小部分人工标签比较一致性；
- 明确标注不等于人类或专业判断。

---

## 5. 学术报告与相关工作

### 5.1 论文式主报告

新增 `docs/research/RESEARCH_REPORT.md`，建议同时导出 PDF。正文按以下结构：

1. Abstract
2. Introduction
3. Research Questions and Contributions
4. Related Work
5. System and Safety Boundary
6. Data and Post-Training Methods
7. Experimental Protocol
8. Results
9. Ablation Studies
10. Failure Analysis
11. Statistical Analysis
12. Human Evaluation
13. Threats to Validity
14. Ethics, Safety and AI Assistance
15. Reproducibility
16. Conclusion
17. References

篇幅目标：

- 正文约 6–10 页；
- 附录保存超参数、完整表格、rubric、额外失败案例和运行清单；
- 所有图表自动从机器可读结果生成，禁止手工填写数字。

### 5.2 Related Work

`docs/research/RELATED_WORK.md` 至少覆盖：

- Instruction tuning / supervised fine-tuning；
- LoRA 与 QLoRA；
- preference optimization 与 DPO；
- RLHF、RLVR、PPO/GRPO 类方法；
- Tool use、ReAct 与 function calling；
- RAG 与 grounded generation；
- Agent safety、prompt injection 和 deterministic guardrails；
- sensitive-domain AI evaluation。

要求：

- 优先引用原始论文、官方技术报告和正式文档；
- 使用统一 BibTeX；
- 每个引用说明其与本项目的关系，而不是只堆文献；
- 不把工程库文档当作算法原创论文；
- 区分本项目复现的已知方法与真正的工程/实验贡献。

### 5.3 Threats to Validity

`docs/research/THREATS_TO_VALIDITY.md` 必须讨论：

- 小数据集与领域范围；
- 合成数据偏差；
- AI-only 数据审查；
- 单研究者设计和评价偏差；
- release gate 的自适应过拟合；
- sealed test 的保密限制；
- 随机种子与算力限制；
- 4B 单次确认的局限；
- 确定性安全测试与真实安全的差距；
- 无临床专家和无真实用户研究；
- 单 GPU 与低并发 serving 的外部有效性；
- 模型/API 版本变化导致的复现风险。

---

## 6. 科研可复现性与证据发布

### 6.1 证据目录

轻量证据必须纳入 Git，不再把全部证据置于被忽略的 `artifacts/`：

```text
reports/
└── research/
    ├── manifests/
    ├── raw_metrics/
    ├── statistical_analysis.json
    ├── human_evaluation/
    ├── figures/
    ├── tables/
    └── final_claim_evidence.json

artifacts/
├── index.json                  # 必须跟踪
└── heavy/                      # 可忽略，权重放外部存储
```

每个运行 manifest 至少包含：

- run ID、UTC 时间；
- Git commit SHA、dirty flag；
- 模型 ID、revision、tokenizer/chat-template hash；
- parent adapter SHA-256；
- dataset/version/hash；
- 完整 config 和实际 command；
- Python/CUDA/driver/library versions；
- GPU 型号、显存、运行时长和 GPU 小时；
- seed；
- train/dev/release/sealed 数据边界；
- metrics 文件和原始输出 hash；
- accepted/rejected 状态与原因。

### 6.2 模型权重发布

- 大型 adapter 不直接提交普通 Git；
- 使用 Hugging Face、GitHub Release 或明确的外部制品仓库；
- `artifacts/index.json` 保存下载地址、license、文件大小和 SHA-256；
- 提供 `scripts/fetch_release_artifacts.py`；
- Compose 和 verifier 在缺失 adapter 时给出明确下载指令；
- 禁止静默回退到 base model；
- 公开最终 adapter 前检查基础模型和训练数据许可。

### 6.3 环境与 CI

主支持环境：

- Ubuntu 22.04/24.04 或 WSL2；
- Python 3.12；
- CUDA、bitsandbytes、TRL、PEFT、Transformers、vLLM 使用明确锁定组合；
- CPU-only 与 GPU requirements 分离；
- 平台相关依赖使用 environment marker。

CI 至少包括：

- Linux CPU 单元/集成测试；
- Windows 基础导入、编码、RAG checksum 测试；
- JSON/JSONL/schema 校验；
- 数据泄漏与 hash 验证；
- 文档链接与 claim-evidence 检查；
- sealed test 防误用检查；
- research manifest schema；
- 可选手动 GPU workflow；
- clean-clone deterministic demo。

同时修复：

- RAG 文档 CRLF/LF 导致的 checksum 失配；
- 所有文本读取显式指定 UTF-8；
- README 的 Linux/WSL 与 Windows 命令边界；
- `nvidia-cufile` 等平台依赖；
- Compose 对缺失 adapter 的失败提示；
- `LICENSE`、`.env.example`、`SECURITY.md`。

---

## 7. 图表、演示和教师面试材料

### 7.1 必须生成的图表

由脚本从 JSON 自动生成：

1. Base/Prompt/SFT/DPO-only/DPO+repair/GRPO-only/Final 的主指标图；
2. 多随机种子的 mean ± 95% CI；
3. GRPO reward component 消融；
4. Task Success 与 Recovery Success；
5. Safety 能力/过拒绝权衡；
6. 训练 loss、reward、KL、completion length 曲线；
7. 失败类型分布；
8. TTFT/TPS/并发/显存图；
9. 项目从两个前驱仓库演进到统一研究仓库的时间线。

目标脚本：

- `scripts/generate_research_figures.py`
- `scripts/generate_research_tables.py`

### 7.2 面试包

新增：

- `docs/interview/ACADEMIC_10_MINUTE_TALK.md`
- `docs/interview/ACADEMIC_QA.md`
- `docs/interview/ONE_PAGE_RESEARCH_SUMMARY.md`
- `docs/interview/SLIDE_DECK_OUTLINE.md`
- 更新后的 3 分钟 Demo 和 10 分钟研究演示脚本。

十分钟叙事顺序：

1. 研究问题与动机；
2. 为什么选择 Tool Agent 和敏感领域；
3. 可验证状态环境；
4. 数据边界和实验组；
5. SFT/DPO/GRPO 因果消融；
6. 安全非退化和 reward hacking；
7. 统计与负结果；
8. 真实 GPU serving；
9. 局限；
10. 下一步研究。

老师可能追问的问题必须准备：

- 为什么不做预训练？
- 为什么使用 Qwen3-1.7B/4B？
- DPO+repair 为什么不能算纯 DPO？
- GRPO 与 PPO、RLVR 的关系是什么？
- reward 如何避免被模型钻空子？
- 为什么现有 frozen suite 不再算真正 test？
- 单 seed 有什么问题？
- 为什么 deterministic safety 高分不是临床安全？
- 合成数据和 AI review 会带来什么偏差？
- 哪些工作由本人完成，哪些使用了 Codex/API/AI 协助？

---

## 8. 分阶段执行路线

### Phase A0：建立学术增强基线

任务：

- 冻结当前 `main` commit 和 Phase 0–12 文档；
- 创建学术增强版本，例如 `v0.2.0-research`；
- 将已有结果统一标为 exploratory；
- 修复当前 clean-clone、artifact、Windows、编码和 CI 问题；
- 建立研究目录、manifest schema 和实验台账；
- 记录两个旧仓库的最终 commit SHA 和迁移清单。

退出条件：

- clean clone 可运行 deterministic demo；
- CPU 主测试通过；
- claim-evidence 无失效链接；
- 当前结果未被重写；
- `PROJECT_EVOLUTION.md` 和迁移 manifest 完成。

### Phase A1：研究协议与预注册

任务：

- 完成 RQ、假设、处理组、主要/次要指标；
- 冻结数据拆分、统计方法和停止规则；
- 明确 exploratory 与 confirmatory 边界；
- 完成 Related Work 初稿；
- 对所有实验配置建立 JSON Schema。

退出条件：

- `PREREGISTRATION.md` 完整；
- 研究配置可由 verifier 解析；
- sealed test 尚未运行；
- 主要假设和统计检验一一对应。

### Phase A2：数据与 sealed test

任务：

- 将现有 frozen-100 降级为 release gate；
- 建立独立的 confirmatory sealed test；
- 实施 group split、语义去重和污染检查；
- 建立 human-eval 样本；
- 冻结所有数据和生成过程的 hash。

退出条件：

- train/dev/release/sealed/human 五层无违规重叠；
- sealed test manifest 已冻结；
- 训练和调参脚本不能读取 sealed test；
- 数据版本、来源、许可和 AI 生成比例可追溯。

### Phase A3：纯处理组复现

任务：

- 复现 T0/T1；
- 训练并冻结 T2 SFT-only；
- 从同一 T2 训练 T3 DPO-only；
- 单独评估 T3 后再构建 T4；
- 从冻结 T4 训练 T5 GRPO-only；
- 单独评估 T5 后再构建 T6。

退出条件：

- 每组都有独立 adapter、manifest 和 metrics；
- parent lineage 全部正确；
- 无 adapter fallback；
- DPO-only 与 repair、GRPO-only 与 repair 被单独报告。

### Phase A4：多 seed 与奖励消融

任务：

- 在 Tier A 对关键处理组运行至少 3 seeds；
- 完成 R0–R4 reward 消融；
- 固定训练预算，避免某组获得不公平额外步骤；
- 运行所有 release gate，但不运行 sealed test；
- 记录失败运行和停止原因。

退出条件：

- 至少 3 seeds 的主指标完整；
- reward component 与外部任务指标可对应；
- hacking audit 完成；
- 无因为看见 sealed test 而进行的配置修改。

### Phase A5：确认性评测与统计

任务：

- 冻结最终模型、代码、统计脚本；
- 对 sealed test 执行一次正式评测；
- 运行 CI、统计分析和敏感性分析；
- 若发现代码 bug，只能修复后建立新的 sealed-test 版本并完整披露；
- 生成图表和表格。

退出条件：

- sealed test 使用次数和时间戳可审计；
- 主要假设都有 CI、effect size 和统计检验；
- 结果自动生成且与原始 JSON 一致；
- 未支持的假设明确标记为未支持。

### Phase A6：人工评测与安全复核

任务：

- 执行盲评；
- 计算一致性；
- 对分歧和潜在不安全输出做质性分析；
- 将 LLM judge 限制为补充分析；
- 更新 Ethics、Model Card 和 Threats to Validity。

退出条件：

- 人工评测身份类型和人数真实披露；
- 无人工评审时明确写出缺失；
- 不出现“临床有效”“专业验证”等越界结论。

### Phase A7：论文式发布与面试包

任务：

- 完成研究主报告、附录、图表、BibTeX；
- 完成一页摘要、十分钟讲稿、Q&A 和 Demo；
- 发布轻量证据、最终 adapter 索引和复现说明；
- 完成 GitHub Release 和 tag；
- 由 fresh clone 执行最终 verifier。

退出条件：

- 报告的每个数字都有机器可读证据；
- 图表可重新生成；
- fresh clone 验证通过；
- README 首屏清楚展示研究问题、方法、主结果和局限；
- 项目可在不依赖两个旧仓库的情况下理解和复现。

### Phase A8：旧仓库退役与删除

任务：

- 导出两个旧仓库的 `git bundle` 或镜像备份到用户控制的离线位置；
- 导出 Issues、Release、Wiki 和最终 commit SHA；
- 更新简历、个人主页和文档链接；
- 检查新仓库没有代码、数据、图片或文档链接依赖旧仓库；
- 运行 legacy coverage verifier；
- 用户对两个准确仓库名再次明确确认；
- 删除：
  - `Scaramcci/Metaware-counseling-Agent`
  - `Scaramcci/Mini-LLM-PostTraining-Lab`

退出条件：

- 新仓库覆盖矩阵全部通过；
- 离线备份可恢复；
- 旧链接均已迁移；
- 删除操作和时间记录在 `LEGACY_MIGRATION_MANIFEST.md`；
- GitHub 上只将当前仓库作为主展示项目。

---

## 9. API、GPU 与本地环境使用边界

### 9.1 CPU/普通环境完成

- 数据 schema、去重、group split、污染检查；
- manifest、hash、lineage 和证据验证；
- Agent/Tool/RAG/Memory/Safety 确定性测试；
- 统计分析和图表；
- 文档、Related Work、报告生成；
- Base API provider 的小规模合同测试。

### 9.2 必须使用 GPU

- SFT、DPO、GRPO 的正式训练；
- 多 seed Tier A；
- Qwen3-4B Tier B 确认；
- adapter cold reload；
- vLLM TTFT/TPS/并发/显存 benchmark；
- 真实模型的 paired output 生成。

GPU 运行必须记录：

- GPU 型号和驱动；
- CUDA/PyTorch/bitsandbytes/TRL/vLLM；
- 峰值显存；
- wall-clock 时间、GPU 小时和失败运行；
- 精度、量化、gradient checkpointing；
- 实际模型与 adapter hash。

### 9.3 可使用外部 API

允许：

- 合成训练候选数据；
- 困难负例和 adversarial case 候选生成；
- 数据交叉审查；
- 辅助 LLM-as-judge 敏感性分析；
- 与闭源模型做非核心参考基线。

要求：

- API 生成内容不得直接进入发布数据；
- 记录 provider、模型版本、prompt hash、参数、时间和成本；
- 生成器与审查器不得使用同一模型实例作为“独立双审”；
- 不上传真实用户数据、秘密、未脱敏对话或受限材料；
- API 结果不作为 sealed test 的唯一来源；
- API 评审不得标为 human review。

---

## 10. 文件与代码交付清单

### 10.1 新增研究文档

- [ ] `docs/research/PREREGISTRATION.md`
- [ ] `docs/research/RESEARCH_REPORT.md`
- [ ] `docs/research/RELATED_WORK.md`
- [ ] `docs/research/references.bib`
- [ ] `docs/research/STATISTICAL_ANALYSIS.md`
- [ ] `docs/research/THREATS_TO_VALIDITY.md`
- [ ] `docs/research/PROJECT_EVOLUTION.md`
- [ ] `docs/research/LEGACY_MIGRATION_MANIFEST.md`
- [ ] `docs/research/AI_ASSISTANCE_DISCLOSURE.md`
- [ ] `docs/research/EXPERIMENT_LOG.md`
- [ ] `docs/research/GPU_USAGE_LOG.md`

### 10.2 新增实验与验证代码

- [ ] `configs/research/confirmatory_v1.yaml`
- [ ] `src/metaware/evals/statistics.py`
- [ ] `src/metaware/evals/research_manifest.py`
- [ ] `scripts/verify_research_protocol.py`
- [ ] `scripts/verify_no_test_leakage.py`
- [ ] `scripts/run_statistical_analysis.py`
- [ ] `scripts/generate_research_figures.py`
- [ ] `scripts/generate_research_tables.py`
- [ ] `scripts/fetch_release_artifacts.py`
- [ ] `scripts/verify_academic_release.py`

### 10.3 新增证据

- [ ] `reports/research/manifests/`
- [ ] `reports/research/raw_metrics/`
- [ ] `reports/research/figures/`
- [ ] `reports/research/tables/`
- [ ] `reports/research/human_evaluation/`
- [ ] `reports/research/statistical_analysis.json`
- [ ] `reports/research/final_claim_evidence.json`
- [ ] `artifacts/index.json`

### 10.4 面试材料

- [ ] `docs/interview/ONE_PAGE_RESEARCH_SUMMARY.md`
- [ ] `docs/interview/ACADEMIC_10_MINUTE_TALK.md`
- [ ] `docs/interview/ACADEMIC_QA.md`
- [ ] `docs/interview/SLIDE_DECK_OUTLINE.md`
- [ ] 更新 `docs/demo/DEMO_SCRIPT.md`

---

## 11. 学术发布验收门槛

只有全部满足，才能宣称项目已经足以替代两个旧仓库并作为高校面试主项目：

### 研究设计

- [ ] 有明确 RQ、假设、主要指标和停止规则；
- [ ] exploratory 与 confirmatory 分离；
- [ ] 有独立 sealed test；
- [ ] pure training stage 与 repair pipeline 分开；
- [ ] 至少一个关键实验具备 3 seeds；
- [ ] 有统计区间和 effect size。

### 证据

- [ ] 无失效 claim-evidence 链接；
- [ ] 每个主结果可追溯到运行 manifest；
- [ ] 轻量指标和图表可公开复现；
- [ ] 最终 adapter 可下载并校验；
- [ ] 失败运行没有被删除或隐藏。

### 学术表达

- [ ] 有 Related Work、References、Threats to Validity；
- [ ] 有论文式主报告和一页摘要；
- [ ] 不使用临床有效、专业验证等不受支持表述；
- [ ] AI 协助和人工贡献真实披露；
- [ ] 图表和数字由脚本生成。

### 工程复现

- [ ] Linux clean clone 测试通过；
- [ ] Windows 编码和 checksum 测试通过；
- [ ] CI 存在且通过；
- [ ] Compose 对 adapter 的行为明确；
- [ ] LICENSE、环境示例和安全说明齐全。

### 旧仓库覆盖

- [ ] Counseling Agent 的 API、RAG、Safety、Eval 能力均有新证据；
- [ ] Mini-LLM Lab 的 Tokenizer/Data、SFT、DPO、GRPO、Serving、Tool Agent 均有新证据；
- [ ] nanoGPT/预训练被明确列为有意排除；
- [ ] 旧项目失败经验和研究演进已迁入新文档；
- [ ] 新仓库不依赖旧仓库链接即可独立理解。

---

## 12. 最终 Definition of Done

项目完成后，教师应能够只查看当前一个仓库就回答：

1. 研究问题是什么？
2. 为什么选择这些模型和后训练方法？
3. 数据如何构建、拆分、审查和防泄漏？
4. SFT、DPO、GRPO 的纯效果分别是什么？
5. repair pipeline 额外贡献了什么？
6. GRPO reward 是否真的改变了环境状态成功率？
7. 是否存在 reward hacking、安全退化或能力回退？
8. 结果是否跨随机种子稳定？
9. 统计不确定性和研究局限是什么？
10. 哪些结果是探索性的，哪些是确认性的？
11. 如何在新环境复现代码、指标和模型？
12. 用户本人、Codex、外部 API 和人工评审分别贡献了什么？

最终项目应形成以下一句准确陈述：

> 本项目研究了单卡条件下 SFT、DPO 和可验证奖励 GRPO 对安全约束 Tool Agent 的增量影响，通过独立处理组、状态级奖励消融、多随机种子、封存测试、统计分析和失败审计，区分模型训练收益、修复管线收益与确定性安全控制层收益；项目用于科研与工程展示，不宣称临床有效性。
