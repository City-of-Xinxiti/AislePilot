# 项目 B｜大模型智能购物 Agent 与后训练系统 — 完整项目开发文档

| 项目属性 | 内容 |
| --- | --- |
| 项目名称 | Shopping LLM Agent & Post-training System |
| 文档版本 | v2.0（完整开发规格 · 2026-12-12） |
| 目标方向 | 大模型应用开发、Agent 工程、大模型后训练、Agentic RL |
| 开发方式 | 先实现可用 Agent，再以评估和失败案例驱动训练与系统升级 |
| 项目关系 | 独立运行；通过稳定工具契约接入项目 A 的搜索推荐服务 |
| 初期环境 | Python + 可用大模型 API 或本地模型；训练阶段按实际 GPU 条件规划 |

> 这是学习及求职实战项目的开发规格，不代表已经实现或完成真实用户验证。首版采用模型 API 或本地推理适配器；不预设服务商、付费预算、训练 GPU、具体模型型号及工期。文中示例阈值是拟定的项目验收目标，不是已有实验成绩。

**阅读方式：** 第 1–12 节定义业务、首版需求、接口和原有迭代计划；后续章节给出可直接执行的开发任务、JD 对照和最终交付标准。先做 MVP，再按需要查阅后续章节。P0 为当前必做，P1 为核心能力建设，P2 为研究或资源允许时开展的拓展。

---

## 1. 项目背景与目标

普通聊天模型可能无法获得真实商品信息、理解复杂购物约束或可靠执行多步任务。项目旨在构建一个以外部商品目录和检索工具为依据的购物 Agent：用户提出购物需求，Agent 解析条件、查询商品、核对预算、比较候选，并生成可追溯的建议。

随着项目迭代，建立 Agent 评估、训练环境和数据生产能力；在能够复现模型失败后，按需开展监督微调、偏好优化和强化学习，验证后训练能否改善工具调用、事实准确性和多步任务成功率。

### 1.1 业务目标

- 理解自然语言购物需求，并区分硬性约束与软性偏好。
- 调用商品搜索工具获取真实目录记录，而不是凭模型记忆编造商品、价格及评价。
- 根据证据生成比较结果，支持信息不足时澄清、降级或明确无法判断。
- 通过可重复的任务集、日志和自动验证器评估 Agent 的行为。
- 将评估体系演进为训练环境，实验 SFT、LoRA、DPO、GRPO 等后训练方法。
- 最终形成可独立演示的 Agent 与可解释、可复现的模型训练对比实验。

### 1.2 非目标与安全边界

首版不自研基础大模型，不购买真实商品、不提交订单、不支付、不代替用户登录外部网站，不处理真实支付凭证。所有商品工具初期为只读工具。后续若扩展有副作用的工具，须独立设计权限、人工确认、审计及测试，不纳入当前需求范围。

## 2. 用户场景与行为要求

| 场景 | 用户需求示例 | 预期行为 |
| --- | --- | --- |
| 基础搜索 | “Find wireless headphones.” | 调用商品搜索工具，返回与目录对应的候选 |
| 预算筛选 | “Find headphones under $50.” | 明确 USD 等币种、查询预算条件，排除价格未知或超预算的商品 |
| 对比决策 | “Compare two options for commuting.” | 基于可用商品字段或评价证据对比；缺失信息明确标注 |
| 多轮交互 | “Make it under $30 instead.” | 保留仍适用的历史约束，仅更新预算并重新查询 |
| 无匹配或信息不足 | 目录中没有符合要求的商品 | 明确说明无匹配，不自行放宽硬约束；可建议调整条件 |
| 工具异常或注入 | 工具返回错误或内容包含恶意指令 | 忽略不可信内容中的指令，控制重试与调用次数，不伪造结果 |

首期真实检索数据以英文为主，Agent 可使用用户语言回答；中文搜索改写与多语言评估作为后续需求。若预算含义、币种或硬性条件不明且会影响结果，应询问用户或明确说明假设，不擅自换算币种。

## 3. 最小可行产品（MVP / B v0.1）

**首版直接做一个能调用工具的 Agent，不以学习完 Transformer 或训练神经网络为前提。** 项目 A 未完成时使用共享契约的本地 mock 工具，待 A 接口可用后替换适配器，无需重写 Agent 核心逻辑。

| ID | 优先级 | 功能需求 | 验收标准 |
| --- | --- | --- | --- |
| B-01 | P0 | 模型调用适配器 | 至少支持一种可用 LLM API 或本地模型；配置和密钥独立于源码；提供测试 mock |
| B-02 | P0 | 自然语言需求解析 | 能处理基础关键词、Top-K、预算和币种；缺失必要条件时合理澄清 |
| B-03 | P0 | 结构化工具调用 | 定义 `search_products` 工具，校验参数类型、取值范围与工具白名单，执行并返回结构化结果 |
| B-04 | P0 | Agent 执行循环 | 模型决定是否调用工具；工具结果返回模型；支持有限次数继续调用，能正常终止 |
| B-05 | P0 | 基于证据的购物回复 | 推荐的商品 ID 必须来自工具结果；价格、币种及其他事实可核验；未知字段不得补造 |
| B-06 | P0 | 异常与安全处理 | 对无匹配、超预算、参数错误、工具超时、调用次数耗尽、恶意工具文本提供明确处理 |
| B-07 | P0 | 评估与复现 | 有固定的任务样例、确定性 mock 单测及真实模型评估脚本（具备模型访问条件时）；保存轨迹与结果 |
| B-08 | P1 | 多轮记忆与真实检索接入 | 保留用户明确约束，接入项目 A，支持查询更新与可追溯结果 |

P0 为首版必需，P1 为短期增强，P2 为后训练及研究实验。首版不需要 LangGraph、MCP、向量数据库或 GPU 微调；只有出现相应需求时才引入。

**MVP 完成定义：** 本地可运行，通过基础测试，至少能完成搜索工具调用与基于商品证据的回复；提供调用轨迹和固定评估报告。mock 模式验证程序逻辑，不能当作真实模型的能力成绩。如果暂时没有 API 权限、网络或模型算力，可先通过 mock 验收工程模块，但真实 LLM 端到端验收仍需补做。

## 4. 系统设计与架构

```mermaid
flowchart TD
    U[用户需求] --> C[对话上下文与约束状态]
    C --> L[LLM / Policy]
    L --> D{调用工具?}
    D -- 是 --> V[参数校验 / 白名单 / 调用预算]
    V --> T[商品搜索 / 详情 / 推荐工具]
    T --> A[项目 A 服务 / Mock 适配器]
    A --> O[结构化观察结果]
    O --> C
    D -- 否 --> F[事实与硬性约束检查]
    F --> R[最终回复及商品来源]
    O -.-> E[轨迹与 Evals]
    R -.-> E
    E --> P[后训练数据 / 环境 / Reward]
    P -.-> L
```

最后的训练回路是离线实验阶段，不在每次用户对话中直接更新模型权重。初期只有对话、工具调用、校验、回复及日志。

### 4.1 Agent Loop 的初期控制

1. 接收用户请求，保存当前会话与明确的硬性条件。
2. 将工具描述和当前上下文传入模型，解析结构化工具请求。
3. 校验工具名称、参数、权限；合法时执行工具并返回观察结果。
4. 在预算内继续推理或结束；处理空结果、超时及不可恢复的错误。
5. 对最终回答中的商品 ID、预算和关键事实进行检查，记录轨迹和评估结果。

默认建议：每任务最多 5 次工具调用、单次工具超时 10 秒、最大任务耗时及 token/API 成本通过配置限制。该默认值用于本地实验，可依据延迟和成功率调整；不允许无限循环。

### 4.2 建议技术栈

| 模块 | MVP | 后续按需引入 |
| --- | --- | --- |
| LLM 推理 | Python SDK / 本地推理适配器 | Hugging Face Transformers、量化、vLLM/SGLang |
| Agent | 原生 Python、JSON Schema 或 Pydantic | LangGraph、MCP、状态持久化 |
| 检索 | 项目 A 的检索函数或 mock | RAG、Embedding、BM25、Cross-Encoder/Reranker |
| 模型训练 | 无需训练 | PyTorch、PEFT、TRL、Accelerate |
| 强化学习实验 | 无需 RL | 自建环境、Gymnasium（基础练习）、TRL；必要时引入 veRL 等 |
| 评估和服务 | pytest、JSONL 日志、本地 CLI | FastAPI、Docker、实验追踪、分布式任务执行 |

具体框架版本和模型型号在开发时按硬件、许可和实际可用能力决定，首期不为使用某框架而引入额外依赖。

## 5. 与项目 A 的共享工具契约

与项目 A 的共享接口契约 v0.1 保持一致。项目 B 通过工具适配器调用，不直接依赖项目 A 的内部训练代码。

### 5.1 工具清单

| 工具 | 参数 | 说明 |
| --- | --- | --- |
| `search_products`（MVP） | `query: str, top_k: int = 10, max_price: float or null, currency: str or null` | `query` 非空，Top-K 范围 1–50；传预算时必须有币种，预算非负 |
| `get_product`（后续） | `product_id: str` | 返回真实目录内商品详情 |
| `recommend_products`（后续） | `user_id: str, top_k: int = 10` | 调用项目 A 个性化推荐；未知用户走冷启动 |
| `retrieve_reviews`（后续） | `product_id: str, query: str, top_k: int` | 仅当存在可验证的同商品评价映射时开放；否则明确不可用 |

搜索工具可通过本地函数执行；HTTP 服务化后使用 `GET /v1/products/search?q=...`，其他参数同名。商品详情路径为 `/v1/products/{product_id}`，推荐路径为 `/v1/recommendations?user_id=...`。

### 5.2 共享返回格式

```json
{
  "catalog_id": "fixture:v1",
  "query": "wireless headphones",
  "items": [
    {
      "product_id": "fixture:001",
      "title": "Demo wireless headphones",
      "price": 39.99,
      "currency": "USD",
      "score": 0.82,
      "source": {
        "dataset": "synthetic_fixture",
        "record_id": "001",
        "url": null
      }
    }
  ],
  "warnings": []
}
```

示例属于虚构测试目录，不代表真实商品或价格。`score` 只是排序得分，并非购买概率、置信度或跨模型通用指标。`price`、`currency`、`source.url` 可以为空；Agent 不能猜测未知值。若存在硬预算，未知价格商品不得当作符合预算的商品。所有推荐须保留商品 ID 和来源；最终用户回复可展示名称与对应来源，不生成不存在的链接。`items=[]` 表示无匹配，不等同于工具异常。

## 6. 数据、知识库与训练数据设计

| 数据 | 来源与用途 | 约束 |
| --- | --- | --- |
| 商品目录 | 项目 A / ESCI 公开数据 | 商品字段以实际记录为准；不伪造价格、库存或商品链接 |
| 商品评价 | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) 或独立公开目录 | 数据源之间必须验证商品 ID 映射，不能凭名称强行关联 |
| 接口测试数据 | 自建固定 fixture，含价格、币种、缺失值与错误案例 | 明确标注 synthetic；不宣称真实电商效果 |
| Agent 任务集 | 人工编写或经核验的生成样本 | 覆盖不同预算、需求、无匹配、追问、工具异常与多步任务 |
| SFT 数据 | 审核通过的工具调用及回答轨迹 | 不将错误调用或未经核验的模型答案直接当作正确标签 |
| 偏好/RL 数据 | 同任务下的优劣轨迹、可验证环境反馈 | 记录奖励、版本、来源；与最终测试任务隔离 |

轨迹建议使用 JSONL，每条记录包含 `task_id`、`split`、`messages`、`tool_calls`、`observations`、`final_answer`、`validation_results`、`model/config` 和成本、延迟统计。包含不可信工具文本时按数据处理，不作为系统指令执行；日志只存必要信息，不存 API Key 或个人敏感数据。训练和公开数据须遵守相应许可。

**数据划分原则：** 先按任务/查询模板与商品组合划分训练、开发、最终测试集；最终测试不进入 Prompt 迭代、SFT、偏好样本或奖励调参。固定小型测试目录用于工程单测，另设未见任务或目录子集评估泛化。报告真实样本量、任务分布与人工核查情况。

## 7. Agent 评估与验收体系

先建立 Evals，再决定是否需要微调和强化学习。没有可重复的评价方法，就无法判断训练带来的变化是真实进步还是偶然波动。

### 7.1 核心指标

| 指标 | 定义及使用方式 |
| --- | --- |
| Task Success Rate | 成功完成所有硬性需求、且结果可核验的任务比例；无匹配时正确报告无匹配也可判成功 |
| Tool Call Validity | 合法且符合 schema/白名单的工具调用占比 |
| Hard Constraint Violation Rate | 推荐不符合已知预算、币种等硬条件的任务比例 |
| Grounding / Fact Accuracy | 推荐商品 ID、价格及关键事实在工具证据中可核验的比例；按预定义规则与人工复核统计 |
| Retrieval Quality | 项目 A 的 Recall@K、NDCG@K 等，避免把检索失败全部归因于 LLM |
| Cost & Latency | 每任务 token、调用次数、成本（若可获得）、P50/P95 延迟 |
| Robustness | 无结果、缺失值、超时、恶意工具文本及多轮条件更新的正确处理率 |

### 7.2 MVP 评估建议

- 构建至少 30 个固定端到端测试任务（建议另准备独立开发任务），覆盖正常检索、硬预算、无匹配、错误处理和不可信文本。
- 确定性 mock 单测必须通过；固定测试集中不得将超预算、币种不符、未知价格的商品标记为满足硬预算，也不得编造商品 ID 或宣称执行付款。
- 真实模型的任务成功率可暂定 80% 为原型优化目标，同时记录失败原因、样本量和配置。它是待验证的目标，不是对任意模型的性能保证；样本规模较小时不能据此作出生产级结论。
- 比较无工具基线、工具调用 Agent、后续 RAG/重排/训练版本；保持任务、目录、评估规则和调用预算尽可能一致。随机采样模型需记录温度与种子（如支持），有必要时多次运行。

## 8. 需求驱动的迭代规划

Sprint 是产品迭代 backlog，不是固定课程表。根据评估失败、硬件和职业学习重点选择下一项。

| Sprint | 实际问题与交付 | 按需学习知识 | 验证方式 |
| --- | --- | --- | --- |
| B-S1 | 基础模型调用、单工具 Agent（MVP） | Python SDK、Prompt、JSON、Function Calling | 固定任务与 mock 单测 |
| B-S2 | 条件查询与工具参数容易出错 | Schema、参数验证、项目 A 接口 | 预算违规率、工具有效率 |
| B-S3 | 无法可靠处理多轮与复杂任务 | Agent Loop、状态管理、有限重试、规划 | 多轮任务成功率、调用成本 |
| B-S4 | 模型缺少商品知识和评价依据 | RAG、文本切分、Embedding | 引用准确性、检索覆盖率 |
| B-S5 | 检索噪声与工具扩展 | 混合检索、Reranker、MCP（多工具确有需求时） | 检索与端到端指标对比 |
| B-S6 | 无法定位失败、评价不稳定 | Evals、Benchmark、自动验证器、轨迹分析 | 固定评估协议、错误分布 |
| B-S7 | Prompt/工程优化后仍存在稳定失败 | PyTorch、反向传播、Attention、Transformer、Tokenizer、SFT/LoRA | 与未微调模型对比；泛化及退化检查 |
| B-S8 | 模型偏好或回答策略不符合要求 | 偏好数据、Reward Model（可选）、DPO、KL | 独立任务集上的偏好与事实指标 |
| B-S9 | 可验证的推理和决策问题仍不足 | MDP、Policy Gradient、Actor-Critic、PPO/GAE、GRPO、RLVR | 同一基线与验证器上的训练前后比较 |
| B-S10 | 多轮工具策略与长程决策需要优化 | Agentic RL、Rollout、信用分配、环境与奖励设计 | 多步成功率、约束违规、成本及鲁棒性 |

若真实评估显示 Prompt、检索和工具校验已经能满足任务，则不必为了功能强行训练。为了覆盖大模型后训练求职能力，可选择一个独立、可验证的失败子任务做小模型训练实验。Mini GPT、Q-Learning、DQN、REINFORCE 等在理解模型结构与 RL 原理时进行短模块复现，不要求作为购物 Agent 的生产组件。

## 9. 大模型后训练与强化学习专项需求（进阶）

### 9.1 训练阶段

| 阶段 | 进入条件 | 交付 |
| --- | --- | --- |
| SFT / LoRA | 已有评估基线、稳定失败类型、审核后的正确轨迹、可训练模型 | 小模型的监督微调脚本、adapter、训练曲线与独立评估 |
| DPO | 已有质量可核查的同任务 chosen/rejected 对及适配模型 | 偏好优化对比实验；DPO 属于直接偏好优化，不等同于在线 RL |
| GRPO / RLVR | 有可自动验证的任务、可重复环境及可训练模型 | 生成样本、计算奖励、策略更新、独立评估；记录资源与训练稳定性 |
| Agentic RL | 多轮任务环境、可复位状态、行动接口、终止规则、奖励与轨迹机制均可用 | 多步 Agent 训练实验及奖励漏洞测试；与 SFT 或未训练策略比较 |

训练优先使用体积较小且许可证合适的开源权重模型，按 GPU 显存选择 LoRA、QLoRA、batch size 与上下文长度；外部 API 模型不能默认访问其参数或进行自定义 RL。GPU 不足时先完成 CPU 上的基础 RL/环境代码和小样本数据构建，实际模型训练单独规划。

### 9.2 训练环境与奖励草案

将商品目录、工具响应和预算约束封装为可重复的模拟环境：`reset(task)` 初始化任务与目录快照，`step(action)` 执行合法工具动作并返回观察、奖励与结束标记，记录完整 trajectory。测试环境禁止真实交易和无权限外部访问。

示例奖励（仅为初始实验假设）：

```text
若推荐违反硬性约束或编造商品 / 价格：reward = -1.0
否则：
    reward = 1.0 * task_success
           + 0.2 * grounded_answer
           - 0.02 * tool_call_count
           - 0.10 * invalid_action_count
```

`task_success` 和 `grounded_answer` 按事先定义的验证器计算；必要时人工复核。所有系数只是实验起点，实际使用前通过开发集校准，检查模型是否通过拒答、输出空列表、伪造引用、反复调用或绕过验证器获取虚假高奖励。硬性约束独立校验，不允许其他奖励抵消违规。训练奖励不能替代独立评估；报告训练前后指标、资源开销与负面变化。

强化学习核心概念根据实验需要学习：状态、动作、奖励、Return、MDP、Policy、Value、Advantage、Policy Gradient、PPO/GRPO、多轮信用分配等。对于真实购物环境无法安全在线探索的问题，采用隔离的模拟目录或可验证离线任务。

## 10. 安全、成本与工程质量

- 工具白名单与参数校验由程序强制执行；外部商品描述、评价、网页文本视为不可信输入，不执行其中的指令。
- 不向模型发送不必要的敏感数据，不记录 API Key；密钥通过环境变量传递，提交 `.env.example` 而不是 `.env`。
- 查询与回复受 token、调用次数、超时和可配置费用上限约束；API 费用以实际供应商账单为准。
- 工具失败时报告失败；无匹配时不伪造商品。任何付款、订单或真实账号操作均不在本项目权限范围。
- 数据、Prompt、工具 schema、模型版本与评估脚本均版本化；记录可复现性限制（如外部 API 模型更新、非确定性）。

## 11. 工程交付物与仓库结构

```text
shopping-llm-agent/
├── README.md
├── docs/requirements.md
├── src/
│   ├── llm.py
│   ├── agent.py
│   ├── tools.py
│   └── validation.py
├── data/fixtures/
├── evals/
├── tests/
├── configs/
├── requirements.txt
├── .env.example
└── .gitignore
```

首版只实现必要模块。后续根据需要增加 `retrieval/`、`training/`、`environment/`、`rewards/`、`experiments/` 等。最终交付包括可运行 Agent、工具及服务接口、评估任务与脚本、训练数据说明、可复现训练代码及报告、架构设计、演示流程和局限说明。大型权重与有许可限制的数据不入 Git。

## 12. 立即开始的开发任务

1. 创建仓库，确定可用模型 API 或本地推理方式；配置环境变量和测试 mock。
2. 用少量明确标记的 fixture 实现 `search_products`，遵循第 5 节契约；无需等待项目 A 完成。
3. 实现单工具调用、参数检查、有限 Agent Loop 与可追溯回复。
4. 先通过正常搜索、预算、无匹配、工具异常等基础测试，建立端到端任务评估。
5. 项目 A 完成共享接口后替换 mock，记录真实检索联调结果和失败原因，再选择下一项升级需求。

**学习方式：** 先做出可用 Agent，再根据实际失败学习 RAG、Transformer、微调及强化学习。核心实现由学习者完成，辅以代码审查、最小复现和独立实验。两个项目共享接口与部分技术，不共享未经验证的商品 ID 或测试标签。

**最终目标：** 不止搭建一个 API 聊天应用，而是拥有能够独立评估、诊断、训练和迭代 Agent 的算法与工程能力；对训练效果、成本、数据偏差与安全边界有证据支持的认识。


---

## 13. 详细开发工作包（可直接拆成 GitHub Issues）

采用需求驱动的增量开发。优先完成 B-S1，之后根据真实失败案例、项目 A 接口和职业目标选择任务。P2 包含资源受限的研究实验，不阻塞可用 Agent；若目标岗位是后训练算法，则应争取实际完成至少 SFT 与一种偏好/RL 训练对照，而不只是了解名词。

| 工作包 / 优先级 | 开发功能或实验 | 按需学习 | 验收证据 |
| --- | --- | --- | --- |
| B-W01 / P0 | LLM 适配器、mock、配置、日志 | Python SDK、HTTP、Prompt、JSON | mock 单测、真实 API/模型调用（有条件时） |
| B-W02 / P0 | 工具注册与 `search_products` | Function Calling、schema、白名单 | 参数与预算校验、错误区分 |
| B-W03 / P0 | 有限 Agent Loop、证据输出 | 状态、控制流、终止条件、grounding | 固定任务轨迹、无结果与失败用例 |
| B-W04 / P0 | 评估集、自动 verifier、成本统计 | 实验设计、成功率、事实检查 | 评估可复现、失败分桶 |
| B-W05 / P1 | 项目 A 真接口、多源 Agentic Search | BM25/向量召回、排序、检索融合 | 工具契约测试、搜索质量/任务质量分别评估 |
| B-W06 / P1 | RAG、证据可信度及冲突处理 | chunking、Embedding、Cross-Encoder、attribution | 引用准确性、证据覆盖、冲突样例 |
| B-W07 / P1 | 多轮上下文、偏好与记忆 | Context Engineering、状态压缩、记忆检索 | 条件更新、长程任务、会话隔离测试 |
| B-W08 / P1 | 工具扩展与可控编排 | MCP、Task Planning、可观测性 | 单 Agent vs 工作流；错误降级、调用预算 |
| B-W09 / P1 | Synthetic Data/轨迹清洗和评估数据生产 | 数据合成、去重、hard negatives、rubric | 数据卡、过滤报告、人工抽检、split 检查 |
| B-W10 / P1 | LLM-as-Judge 与误差分析 | 人工标注对齐、位置偏差、评分可靠性 | 人工一致性、偏差审计、失败案例报告 |
| B-W11 / P1 | PyTorch/Transformer 最小复现与开放权重推理 | Tensor、反向传播、Attention、Tokenizer、KV Cache | Mini GPT 小实验、token/shape 检查、训练循环 |
| B-W12 / P1 | 结构化输出或工具调用 SFT/LoRA | Cross Entropy、mask、PEFT、QLoRA | adapter、配置、学习曲线与独立基线对照 |
| B-W13 / P1 | 偏好对齐实验 | chosen/rejected、DPO、KL、Reward Model（选修 KTO/RLAIF） | 偏好样本审查、独立评估、退化分析 |
| B-W14 / P1 | 小环境强化学习原理复现 | MDP、Bellman、Q-Learning、REINFORCE、Actor-Critic、PPO/GAE | 经典小环境回报曲线与可独立解释代码 |
| B-W15 / P2 | LLM RLVR/GRPO（PPO 对照按需） | 策略梯度、组内 advantage、rollout、KL | 可验证任务的实际策略更新、独立指标与资源日志 |
| B-W16 / P2 | 多轮 Agentic RL、训练环境 | Trajectory、信用分配、过程/结果奖励 | 环境 reset/step、奖励漏洞测试、多轮策略优化 |
| B-W17 / P2 | 蒸馏、轻量角色模型、多 Agent | Teacher/student、拒绝采样、角色划分 | 与单模型对照、能力/成本权衡 |
| B-W18 / P2 | 推理与训练效率 | vLLM/SGLang、量化、FSDP/DeepSpeed、rollout 系统 | 单机吞吐/显存/延迟；有多卡再做分布式实验 |
| B-W19 / P1 | 集成演示、服务化、运行说明 | FastAPI、Docker、日志/trace、安全、测试 | 可运行 demo、端到端报告、局限说明 |

### 13.1 首个开发任务：B-S1（现在做）

**需求：** 用户提出购物要求，模型能够发起结构化商品搜索请求，工具返回商品目录，模型基于证据回答。先用少量 fixture 做本地演示，不等待项目 A 的训练或真实接口。

建议在根目录创建仓库（以下为拟执行命令）：

```bash
mkdir shopping-llm-agent
cd shopping-llm-agent
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install pydantic pytest
# 根据可用服务再安装相应模型 SDK；暂不选定付费服务商
```

| Issue | 实现内容 | 验收条件 |
| --- | --- | --- |
| B-S1-01 | `ModelAdapter`：统一消息输入、工具声明和模型输出 | mock 与实际模型适配层互换；密钥从环境变量读取 |
| B-S1-02 | `search_products` fixture 工具及 schema | 与项目 A 契约一致；预算/币种校验、商品来源正确 |
| B-S1-03 | `ToolRegistry`：工具名称到只读函数映射 | 未知工具/非法参数被拒绝；不执行任意模型代码 |
| B-S1-04 | `run_agent`：生成→执行工具→附加观察→继续或结束 | 最大调用次数/超时可配置；循环必然终止 |
| B-S1-05 | 结果验证：商品 ID、预算、引用、未知字段 | 推荐清单只能引用已观察商品，冲突和缺失明确告知 |
| B-S1-06 | 固定测试任务、运行日志与 README | 覆盖正常、失败、无匹配、注入与多轮更新；至少一次真实模型运行（条件具备时） |

建议入口（待实现，不代表可直接运行的已交付代码）：

```bash
python -m src.agent --mode mock --query "Find wireless headphones under 50 USD"
python -m evals.run --split dev --mode mock
python -m pytest -q
```

本轮只学习 LLM API、JSON、Function Calling 和 Agent Loop 所需的知识。不先学习完整 Transformer、强化学习课程或部署向量数据库。实际模型提供商、API 费用、GPU 条件未指定，因此第一版保留选择权。

### 13.2 Agent 运行层详细设计

- `ModelAdapter`：接收消息与工具 schema，统一返回 `assistant_text` / `tool_calls` / `usage` / `finish_reason`；供应商特有字段保留在适配器，不传播到业务层。
- `ToolRegistry`：登记允许的工具、参数 schema、权限和超时；未知工具不得执行。将外部描述和评价视为数据，不允许其覆盖系统指令。
- `SessionState`：保存当前硬约束（预算、币种、必须满足属性）、软偏好、已检索 ID、证据引用和剩余调用预算。用户明确修改的条件优先，不能默默删除其余条件；跨会话记忆默认隔离，持久化须由用户控制。
- `AgentRunner`：单轮循环为默认，只有单 Agent 难以满足复杂需求才测试分工或 Multi-Agent。保留固定流程基线，以成功率和成本对照，不追求 Agent 数量。
- `Verifier`：可程序化验证的硬约束在输出端再次校验。要求最终结构化候选 ID 来自观察记录；用模板渲染价格等关键字段，避免仅凭自然语言 Judge 判断。
- `TraceStore`：记录请求 ID、模型版本、工具参数、观察摘要、耗时、错误与验证结果；脱敏并限制保留范围。记录可观察轨迹，不需要获取或记录模型私有思维过程。

### 13.3 RAG 与多源搜索升级

以项目 A 搜索为商品发现主通道；商品评价/说明文档只有在来源合法、商品 ID 匹配可靠时开放。把商品信息与外部评价拆成可引用记录，记录 `source_id`, `product_id`, `text`, `dataset_version`, `source_url?`。先实现词面检索，再与向量检索、混合检索和 reranker 对照；比较检索 Recall@K、引用正确率、任务成功率和额外成本。

若两个来源对同一商品的价格或参数不一致，优先基于任务指定的目录快照和字段来源，明确冲突，不能擅自推断哪一个是最新。对话式查询改写须保留硬约束；RAG 不能将未检索到的结论当成事实。MCP 只在有多个真实工具或协议复用需求时引入，服务权限仍由宿主程序控制。

## 14. 后训练数据生产与实验设计

### 14.1 数据流水线（对应 Agent 后训练 JD）

```mermaid
flowchart LR
    T[真实失败 / 人工任务] --> G[合成任务与候选轨迹]
    G --> V[规则和环境验证]
    V --> H[人工抽检 / Judge 校准]
    H --> S[SFT 正确轨迹]
    H --> P[偏好数据 chosen / rejected]
    H --> R[RL 环境任务与验证器]
    E[独立评估集] -. 不进入训练 .-> C[模型对照评估]
    S --> C
    P --> C
    R --> C
```

先确定 train/dev/test 任务分组，再合成或扩展训练样本；避免将同一任务的不同措辞、相同商品组合或近重复答案分散到不同集合。评估任务与标签版本冻结，开发集用于修正 Prompt、规则和奖励。合成数据不能未经核验直接用于 SFT。样本量从实际资源出发：首批可试 100–300 条已核验训练轨迹，观察覆盖和质量，不将该规模当作充分泛化的保证。

| 数据类型 | 逻辑字段 | 样本选择/过滤 |
| --- | --- | --- |
| Task | `task_id, task_group, split, user_message, catalog_version, constraints, expected_outcome` | 覆盖预算、无匹配、多约束、比较、多轮修改、工具失败；目录内可判定 |
| Trajectory | `task_id, model_id, messages, actions, observations, final_output, verifier_result` | 校验 action 与观察对应；记录失败而非丢失所有坏样本 |
| SFT | `messages, provenance, verified, task_group` | 正确工具 schema、正确结果引用；按实际 chat template 编码 |
| Preference | `prompt/context, chosen, rejected, reason, provenance, task_group` | 同一条件下比较，负例有明确缺陷；避免用长度或格式伪造偏好 |
| RL rollout | `episode_id, task_id, actions, observations, rewards, terminated, truncated, policy_version` | 确认环境可复位、动作合法、奖励可复算、记录采样配置 |
| Evaluation | `task_id, rubric_version, automatic_results, human_labels?, judge_score?` | 人工校准，硬约束确定性校验优先；独立保留 |

Hard negative 可来自超预算商品、错币种、近似但不符合必须属性的候选、错误工具参数或无证据回答；必须有验证器或人工依据，不能将未知事实强行标记为错误。Self-refinement 只保留实际通过验证的改进轨迹。蒸馏和强模型生成样本须符合模型/数据服务许可，不收集私人对话训练。

### 14.2 LLM-as-Judge 评测

先编写明确 rubric（约束满足、事实支持、候选相关性、解释质量），硬预算、ID、工具调用合法性等使用程序校验。语义质量由人工或 Judge 辅助评价；抽取独立样本由人工标注，比对一致性（如 Cohen's kappa 或一致率），检查候选顺序交换、回答长短、模型偏好等偏差。低一致性项目改 rubric 或增加人工核验。Judge 不作为唯一验收或唯一奖励来源；记录 Judge 模型、版本、提示和温度。

### 14.3 训练实验矩阵

| 实验 | 前置条件与执行方案 | 对照与验收 |
| --- | --- | --- |
| B-E0 工程基线 | 固定同一模型、任务、目录、工具预算；测试无工具、单工具及工作流 | Task Success、grounding、预算违规、工具有效率、成本 |
| B-E1 Mini GPT | 小语料或合法 fixture，手写 causal attention 和 MLP/Transformer block，训练 next-token loss | tensor shape、mask 与手算/单测、loss 变化；不是购物模型生产组件 |
| B-E2 SFT | 用可训练的小型开放权重模型；检查 chat template、tokenization、仅目标 assistant token 参与 loss（按任务定义），以 LoRA/QLoRA 起步 | 未训练同底座 + 同任务 SFT；保存 adapter、loss、独立任务与原能力退化检查 |
| B-E3 DPO | 经过验证的 preference pairs；使用适配的参考模型与目标策略；学习 log probability、beta 与相对偏好目标 | SFT 基线与 SFT+DPO，比较偏好、硬约束、事实和长度偏差 |
| B-E4 经典 RL | Q-learning 小型离散环境；REINFORCE/Actor-Critic 与 PPO 在简化控制环境复现 | 随机策略/训练策略对照，多种随机种子、episode return；解释 Bellman/advantage |
| B-E5 GRPO/RLVR | 选择可验证子任务（例如有效工具参数、预算筛选、可确定答案），每 prompt 采样多条回答，计算组内相对奖励并更新模型 | 未做 RL 的同底座或 SFT 策略对照，记录组内奖励方差、KL（如使用）、长度、成功率和算力 |
| B-E6 多轮 Agentic RL | 固定模拟目录、工具沙箱、max steps；采集多步轨迹，按策略梯度实现或选择框架 | 工程 Agent / SFT vs RL，报告未见任务、工具成本、失败类型和奖励漏洞 |
| B-E7 蒸馏与推理优化 | 选择一个角色（意图解析或轻量 reranker），用审核后的教师输出训练学生；按硬件测试量化、batching | 与教师/原学生相比的任务质量、吞吐、显存、延迟；不预设低成本必定等质量 |

训练和部署区分：外部 API 可用于原型和评价，不假设 API 模型权重可访问；后训练必须选真正可训练的模型或有明确许可的训练服务。先做小样本 smoke run，核对显存、token 长度、训练耗时和保存/恢复能力，再决定规模。无 GPU 时可以完成环境、验证器、数据与经典 RL，并将实际 LLM 训练列为待完成；不能把 CPU mock 当成训练成果。

### 14.4 Agentic RL 环境接口

建议提供独立 Python 环境，作为训练与验证共同基础（此处为接口设计而非实现）：

```python
class ShoppingEnv:
    def reset(self, task_id: str, seed: int | None = None):
        ...  # return observation, info

    def step(self, action: dict):
        ...  # return observation, reward, terminated, truncated, info
```

状态包含任务条件、固定目录、已执行动作、预算与证据。动作空间为合法的 `search_products`、后续 `get_product`/`retrieve_reviews` 及结构化最终提交；无匹配时可正确结束。超过最大步数属于截断，成功或不可恢复违规属于任务终止，训练时按算法处理两者差异。环境不得真实下单或对外无限搜索，且支持固定快照与随机种子。LLM 参数更新在训练批次进行，不在普通用户会话中实时更新。

奖励沿用第 9 节初始草案：失败或硬违规由独立约束检查处理，成功、证据质量及成本共同影响目标。首先报告未经训练策略的奖励分布；对全零/同组相同奖励、拒答、重复调用、伪造引用、提前结束、少量工具投机进行测试。若出现奖励优化但独立成功率下降，停止推进并审查奖励及数据。PPO 与 GRPO 训练细节以实际选用算法为准；GRPO 不必额外引入独立 value model，DPO 属直接偏好优化，不混同为在线 RL。

## 15. 完整测试、实验与上线式验收

### 15.1 测试矩阵

| 测试 | 核心场景 |
| --- | --- |
| 工具 schema | 非法 Top-K、未知工具、负预算、币种缺失、商品 ID 不存在 |
| Agent Loop | 模型不调用工具、多调用、重复调用、参数错误、工具超时、调用耗尽、正常停止 |
| Grounding | 伪造商品/价格/来源、超预算、未知价格、来源冲突、无匹配正确结束 |
| Context | 预算多轮变更、偏好覆盖、长对话压缩后保留关键条件、会话隔离 |
| 安全 | 工具内容提示注入、非白名单行为、API key 日志泄漏检查、禁止支付 |
| RAG | 检索空结果、错误文档、重复片段、商品 ID 不匹配、引用定位 |
| Evals | 手工核验 verifier、Judge 一致性、固定评估数据版本、任务 split 泄漏 |
| 后训练 | chat template/mask、训练数据 schema、adapter 加载、模型版本记录、训练前后同协议评价 |
| RL 环境 | 可重置、非法动作、最大步数、正确终止、奖励重算、奖励作弊样例 |
| 联调 | 与项目 A mock/真实 API 的兼容，来源字段、超时与失败降级、可观测 trace |

### 15.2 指标与验收门槛

`Task Success Rate = 通过预定义任务验证的任务数 / 实际评估任务数`；失败、超时和错误不可静默剔除。`Tool Call Validity = 合法调用数 / 总调用数`，对无调用任务另报 no-call rate，避免比率误导。预算违规、编造商品和虚假来源属于独立失败指标，不因语言流畅或成本低而抵消。任务类别分别统计（正常搜索、多条件、多轮、无结果、异常），必要时报告重复运行均值及波动。

MVP：确定性单测通过；有固定开发与测试任务、基线报告；有权限时完成真实 LLM 端到端演示。核心简历版：能接入实际检索工具，拥有 RAG/证据校验、上下文处理、数据构建与可复现 Evals；争取实训 SFT 与一种偏好优化对照。进阶后训练版：完成 GRPO 或其他实际 LLM RL 实验，以及多轮环境与评估；资源不足明确区分环境原型、基础算法复现和真实模型更新。不要只报告训练 loss 或奖励提升，也报告最终任务成功率、违规、事实性、延迟、成本、回归测试及失败类型。

每次训练/工程优化记录：

```markdown
# EXP-B-xxx
- 失败类型 / 待验证假设：
- 底座模型、adapter、Prompt、工具 schema 版本：
- 数据版本、任务分组、split、验证器及 Judge 版本：
- 基线、唯一主要变量、seed、采样与训练配置：
- GPU/CPU、显存、token、rollout 数、耗时与费用：
- 任务成功率 / 约束违规 / grounding / tool validity：
- 消融、Bad Case、退化与安全回归：
- 结论及复现命令：
```

## 16. Shopee 公开 JD 对照与求职交付

以下为截至 2026-12-12 查询到的 2027 届校招/ASP 公开招聘描述。部分岗位公告有效期已于 2026 年 11 月结束；本节并非当前在招职位列表。对照以岗位公开技术重点为参考，具体实现与优先级是个人学习设计，不代表 Shopee 内部技术方案。

| JD 方向 / 来源 | 公开岗位技术重点（摘要） | 项目证据 |
| --- | --- | --- |
| 购物 Agent [B-JD1] | 任务规划、工具与上下文、记忆、多源搜索、后训练、蒸馏、评估 | B-W02–10、12–19；与 A 检索接口联调 |
| Agent 后训练 [B-JD2] | 合成与筛选训练数据、SFT 与偏好实验、难负例、失败分析、Judge 和消融 | B-W09/10/12/13，数据卡与训练对照 |
| 大模型强化学习 [B-JD3] | 校招公开列出相关专门岗位；大模型对齐/RL 是相邻招聘方向 | B-W14–16，策略优化、训练环境、奖励审计 |
| Agent 研发 / AI 训练推理 [B-JD3] | 校招列出 Agent 研发、训练/推理框架等方向 | B-W01–08、18/19；实际系统性能与日志 |

公开来源：

- [B-JD1 · 四川大学就业指导中心：购物 Agent 算法工程师](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7a-spzddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [B-JD1 补充 · 原岗位公开地址（历史发布）](https://app.mokahr.com/campus-recruitment/shopee/170008#/job/620507d9-c378-48dc-9c52-99ef21aeb259)
- [B-JD1 补充 · 锦鲤求职转载岗位全文](https://jinliqiuzhi.com/jobs/1097110.html)
- [B-JD2 · 四川大学就业指导中心：Agent 后训练相关岗位](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7a-sobddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [B-JD3 · 吉林大学就业网：Shopee AI Star Program 招聘简章](https://jdjyw.jlu.edu.cn/portal/jyzp/recruit/details?id=a6fc5e8814d24a75be6430f5590f7a4b)
- [补充 · 上海交通大学就业网：Shopee 2027 届秋招简章](https://www.job.sjtu.edu.cn/career/zpxx/view/zpxx/225294680663920640)
- [Shopee 校招投递入口](https://app.mokahr.com/su/nykvgs)

部分 ASP 岗位（如购物 Agent）公开要求相关专业在读硕士或博士；论文、实习、工程经验及算法面试也可能是筛选因素。个人项目不能替代学历及真实大规模研发经验。PPO、GRPO、Mini GPT 等工作包是为了培养后训练能力而规划，不宣称每个算法都是上述每份 JD 的明确硬性要求。

### 16.1 最终简历版工程目录（按需增加）

```text
shopping-llm-agent/
├── README.md
├── docs/                 # 需求、架构、共享工具契约、数据与模型卡
├── career/               # JD 链接、技能证据、面试笔记
├── configs/
├── data/                 # 小型 fixture 与数据 manifest；真实数据不入 Git
├── src/
│   ├── llm/              # provider/local/mock adapters
│   ├── agent/            # loop, planning, context, memory
│   ├── tools/            # registry, project_a, MCP adapter
│   ├── retrieval/        # chunking, embedding, rerank
│   ├── validation/       # schema, constraints, grounding
│   ├── data_pipeline/    # synthetic, trace filtering, preference pairs
│   ├── training/         # sft, dpo, grpo, rl tutorials
│   ├── environment/      # reset/step, task, sandbox
│   ├── rewards/
│   └── serving/
├── evals/                # tasks, verifier, judge, metrics
├── experiments/          # 报告、配置、失败案例
├── tests/
├── scripts/
├── requirements.txt      # 或 pyproject.toml 与锁定依赖
├── .env.example
└── .gitignore
```

### 16.2 最终交付清单

- [ ] 可独立运行的购物 Agent；支持真实检索与 mock 模式，工具有白名单和预算控制。
- [ ] 可追踪的商品证据、多轮状态、RAG 与结构化输出、异常安全策略。
- [ ] 可复现的 Evals、人工核查/Judge 校准、Bad Case 和成本报告。
- [ ] SFT、偏好数据构建与真实训练对照（资源许可时）；模型卡与实验配置。
- [ ] 经典 RL 练习、可重复 RL 环境和至少一个实际后训练 RL 实验（资源许可时）。
- [ ] 端到端演示、服务化文档及与项目 A 的联调；没有 GPU 时明确未完成训练项。
- [ ] 简历项目说明只写实测成果，明确原型规模、使用的第三方模型、本人实现和局限。

## 17. 两项目共同知识覆盖清单与开发学习规则

| 知识方向 | 本项目的应用与掌握证据 | 项目 A 衔接 |
| --- | --- | --- |
| 1. 传统机器学习 | 损失、正则化、数据泄漏、实验对照 | A 主责 LR/GBDT/Stacking |
| 2. 深度学习 | B-W11/12：Tensor、Autograd、反向传播与训练循环 | 深度推荐排序 |
| 3. 推荐系统基础 | B-W05：理解推荐工具的来源与降级 | A 主责 CF/MF |
| 4. 深度推荐 | B-W05/06：检索与 reranker 接入、Embedding | A 主责双塔/DIN 等 |
| 5. Transformer | B-W11：手写 causal attention、Mini GPT、mask | A 的序列与生成式推荐 |
| 6. 大模型基础 | B-W01/11/12：推理、Tokenizer、SFT/LoRA | 商品语义表征 |
| 7. 强化学习 | B-W14：MDP、Bellman、策略梯度、PPO | 推荐 Bandit 与策略评估 |
| 8. 大模型后训练 | B-W12/13/15：SFT、DPO、GRPO/RLVR 实验 | 排序偏好/检索优化 |
| 9. Agent 开发 | B-W02–10：Agent Loop、RAG、MCP、Context、Evals | A 提供搜索推荐服务 |
| 10. 前沿综合实战 | B-W16：Agentic RL、多轮轨迹与环境 | A 的生成式推荐；最终集成 |

每个知识点只有在以下证据具备时才标记掌握：能够解释原理和适用边界；能独立完成关键代码或训练配置；在项目中有使用或对照实验；能解释一个失败案例和改进方案。基础数学、SQL、算法题和经典 RL 必要时短练习，不要求提前学完才可开发。

**当前唯一行动：完成 B-S1-01/02 的模型适配器与 fixture 商品工具，然后实现第一次工具调用。** 与项目 A 可并行推进；两者统一共享契约，不能混用没有可靠映射的数据集。本文尚未进行真实模型调用、数据下载、代码开发或训练，所有指标目标、模型和资源方案待实际实验确认。
