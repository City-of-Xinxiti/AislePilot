# AislePilot 对话优化与本地实验

## 购物对话

用户说“想买个麦克风，平时打游戏，偶尔录歌”时，Pilot 将打游戏记为主要用途，录歌记为次要用途。回复先说明近距离摆位、拾音方向与人声占比的关系，再问接在哪台设备上。用户补充台式电脑和键盘噪声后，优先找有 USB 连接依据的商品，推荐理由涉及心形指向时要引用包含该特征的原文。

| 处理步骤 | 输入与行为 | 实现 |
| --- | --- | --- |
| 理解 | 直接处理单一预算、评分、商品序号和常见用途。混合请求交给本地千问 | `agent/routing.py` |
| 更新 | 预算、币种、评分和排序单独保存。约束保留原话、优先级和轮次。推断用于追问 | `agent/decision.py`、`agent/constraints.py` |
| 追问 | 优先确认设备或环境。可根据候选属性的已知覆盖率和信息熵选择追问方向 | `agent/loop.py` |
| 查询 | 通过 AisleRank 搜索、翻页、改写和补查。商品缺币种时保留预算，询问是否先按用途看 | `agent/planner.py` |
| 比较 | 并行读取商品片段和评论统计，一次推理返回索引、引用字段和理由。核对来源后展示卡片 | `agent/recommend.py` |
| 继续对话 | 保留最近三轮消息、早期用户需求摘录、已问方向、待答问题和候选商品。切换品类清空旧目标 | `memory/store.py` |

默认配置为 `PILOT_FAST_PATH=true`、`PILOT_SINGLE_PASS=true`、`PILOT_CLARIFICATION=hybrid`。前两个开关分别控制直接解析和合并推荐。追问可选 `rules`、`model`、`gain`、`hybrid`。gain 可先查候选，hybrid 利用已有商品。各策略由模型组织最终措辞。设置 `PILOT_ROUTER_MODEL` 指定需求解析和重试决策的 Ollama 模型，其他推理继续使用 `PILOT_MODEL_NAME`。

`PILOT_EMBEDDING_DIR` 指向含 tokenizer.json 和 onnx/model_quantized.onnx 的本地模型。向量召回覆盖每件商品的前 64 个片段，按语义与词项重合分数排序，取前 16 项供可选的交叉编码器精排。向量缓存键包含权重和分词器时间戳、目录与片段内容。评论观点通过 `PILOT_REVIEWS_DB` 读取。默认启用词项检索。评论样本与商品规格分开处理。

## 网页、会话和工具

原购物助手工具栏提供购物偏好入口。网关路径以 `/api/pilot` 开头。访问访客数据使用浏览器生成的 `X-Aisle-Visitor` UUID。

| 接口 | 行为 |
| --- | --- |
| GET /v1/preferences | 返回当前访客有效偏好，清理过期条目 |
| PATCH /v1/preferences | 传 text 新增，附 id 修改。ttl_days 可选，省略沿用原到期时间，null 清除期限 |
| DELETE /v1/preferences/{id} | 删除指定偏好 |
| DELETE /v1/sessions/{id} | 删除该访客的会话、重试记录和待恢复决策 |
| POST /v1/chat 或 /v1/chat/stream | 携带 Idempotency-Key 可重试同一轮购物请求。复用最近四次成功结果，同键不同正文返回冲突 |

同一访客串行更新。查询或生成失败后，十分钟内重试相同请求可复用需求决策，重新获取商品。偏好变更使原决策失效。每位访客保存最近 20 条明确偏好，查询时取最多五条。启用向量检索后可按相关度选择。访客标识用于本地浏览器区分数据，账号体系另行接入。

运行 `python -m aislepilot.tools.mcp` 通过标准输入输出提供 JSON-RPC 工具列表和调用。可用工具是 search_products、get_product 和 compare_products。比较时传入一至三条含 product_id、dataset、record_id 的记录以及待核实的 attributes。结果包含来源片段、属性状态与可用评论统计。

## 评估命令

在 AislePilot 目录执行。原 100 项含 70 项开发任务、30 项验收任务。另设 50 项口语盲测，按 LF 换行计算 SHA-256 为 `0679eafb8bcbd22bffab98195cad3c098cf7e68df1ee0f04eb2706d4029c620d`。状态消息、第一段正文、首批商品和完成时间分开统计。模型评审生成 judge.jsonl，人工标签放入 reviews.jsonl，calibration.json 记录交集上的一致率。

```powershell
python -m aislepilot.evaluation.runner data/processed/current
python -m aislepilot.evaluation.runner data/processed/blind --split blind
python -m aislepilot.evaluation.compare data/processed/base data/processed/current
python -m aislepilot.evaluation.latency data/processed/serial.json --base http://127.0.0.1:8090 --rounds 12
python -m aislepilot.evaluation.latency data/processed/dual.json --base http://127.0.0.1:8090 --rounds 3 --concurrency 2
python -m aislepilot.evaluation.judge data/processed/current --limit 10
python -m aislepilot.training.replay data/processed/current
```

## 训练与回放

合成数据以品类和模板分组，8 个训练品类、2 个测试品类。默认导出 3,000 个训练任务、750 个测试任务，从训练集抽取 1,000 个不同任务的单步偏好对。每对通过环境回放检查相同观察下的奖励次序。manifest.json 保存生成参数和数据文件摘要。模型学习根据购物状态选择工具，指标为保留集上正确动作对比一个错误动作的序列概率胜率。

```powershell
python -m aislepilot.training.environment data/processed/phase2-dataset
python -m aislepilot.training.finetune data/processed/models/Qwen3-0.6B data/processed/phase2-dataset data/processed/sft-small --steps 200 --eval-steps 100
python -m aislepilot.training.finetune data/processed/models/Qwen3-0.6B data/processed/phase2-dataset data/processed/dpo-small --sft data/processed/sft-small --steps 100 --eval-steps 100
```

training.replay 从开发集的搜索和详情记录重建候选，用线上约束校验和预算规则生成可推荐集合。按任务 ID 分出回放测试集，训练表格 Q-learning 学习搜索、详情、核对和结束的动作次序。目录快照只覆盖实际记录的商品与操作。此项测量工具流程，完整对话另用固定任务评估。

## 本机实测 · 2026 年 12 月 14 日至 15 日

评估使用本地 Ollama 的 qwen3:14b 和目录 `2f53f73c61d6e9e6fd6e`，固定任务 100 项、150 轮。原版为 `1b5bc95`。各轮原始输入、商品、回答、动作和源码摘要保存在对应实验目录的 run.json 与 traces.jsonl。耗时包含本地机器的并发负载，原版有部分轮次与浏览器测试共享推理服务。开发环境使用一张 RTX 5060 Ti 16 GB 显卡。

| 版本 | 自动通过 | 模型调用 | 商品调用 | 中位耗时 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| phase2-base 原版 | 99/100 | 426 | 156 | 11.139 秒 | 15.561 秒 |
| phase2-current 首次优化 | 100/100 | 138 | 169 | 4.970 秒 | 7.095 秒 |
| phase2-final 修复版 | 100/100 | 140 | 164 | 5.086 秒 | 7.102 秒 |
| phase2-blind 首次口语盲测 | 50/50 | 82 | 106 | 5.000 秒 | 7.147 秒 |
| phase2-retest 口语复测 | 50/50 | 82 | 106 | 5.149 秒 | 6.870 秒 |

原版在“第一次自己换吉他弦”直接讲更换步骤。修复版先说明民谣钢弦和古典尼龙弦的区别，再问琴种。首次优化有 8 轮从有商品变成空结果。修复版将无香、无酒精等明确要求加入检索，并逐项核验评分和参与评分人数。修复后 8 轮均恢复，另有 4 轮新增商品。comparison.json 中 coverage_changes 单列每轮商品有无变化。

修复版 126 轮使用直接解析，平均每轮调用模型 0.933 次。92 轮展示商品，记录身份和引用位置检查均通过。商品检索中位耗时 28 毫秒，证据准备 1 毫秒，比较生成 5,364 毫秒。与目标相比，P95 低于 12 秒，中位数高于 5 秒约 86 毫秒。自动检查涵盖意图、参数、商品来源和引用位置等明确要求，推荐理由是否充分、措辞是否准确仍需读者评审。

首次口语盲测后检查了空结果和回答，再对修复版执行相同的 50 项、100 轮。复测有 4 轮新增商品。两次结果在报告中分开记录。模型评审抽取固定题的前 10 轮，8 轮判为有依据且有帮助，2 轮判为有问题。人工标签为 0，模型评审只供定位样例。

在整套评估后，又对吉他练习、琴弦兼容性和敏感肌洁面等明确的首次购买场景加入经过核对的选购方向与问题。已知琴种、既有偏好、复杂限制或后续对话继续按上下文处理。此改动单独复测 15 个固定追问任务和 10 个口语开场任务，分别通过 15/15、10/10，见 phase2-guided 和 phase2-guided-oral。上表保留整套运行当时的计时。

### 网页计时与模型选择

使用原网页代理发送麦克风开场、耳机搜索和预算筛选三种请求，各重复四次。计时从发请求到收到相应 SSE 事件。正文事件和商品事件分别统计。单人测试有 4 个请求返回商品，双人并发测试有 2 个请求返回商品。

| 请求 | 首段正文中位数 | 首段正文 P95 | 首批商品中位数 | 完成 P95 |
| --- | ---: | ---: | ---: | ---: |
| 单人 12 次 | 152 毫秒 | 6.878 秒 | 6.143 秒 | 6.878 秒 |
| 双人共 6 次 | 161 毫秒 | 12.343 秒 | 6.157 秒 | 12.343 秒 |

模型路由对照选择开发集 9 个追问任务、7 个精确型号空结果任务。两个配置均通过 16 项。用 Ollama qwen3:0.6b 解析、14B 回答，首次运行 P95 为 23.956 秒，模型常驻后中位数 1.404 秒、P95 为 1.815 秒。小模型只承担结构化决策。当前网页使用 14B，明确的简短编辑仍走直接解析。下方训练得到的适配器只在离线环境加载。

### 追问和检索对照

开发集前 10 个追问任务使用同一组输入。交给模型决定动作时通过 9/10，化妆新手选刷子的需求直接返回商品。使用规则、信息增益或混合策略时均通过 10/10。信息增益配置多调用 10 次商品工具。混合策略在这组开场上没有调用商品工具，正文生成仍由千问完成。

开发集 10 个商品任务、12 轮中，默认词项检索和启用本地多语向量、评论样本索引的配置各通过 10/10，中位耗时分别为 5.378 秒与 5.504 秒。这个对照同时改变两项配置。检索相关性仍需逐条标注。16 个路由任务的 14B 默认配置中位耗时为 5.379 秒。

### 工具调用与学习实验

使用 `phase2-final` 开发集生成的 81 个快照场景中，65 个用于学习，16 个用于测试。13 个场景有货币信息缺失，4 个记录了详情补查。三个随机种子 42、43、44 的表格 Q-learning 均完成 14/16 个测试场景，平均每个场景 3.625 步。

离线模型采用 Qwen3-0.6B，权重版本 `c1899de289a04d12100db370d81485cdf75e47ca`。CPU 完成 LoRA 监督微调和 DPO，适配器分别保存在 sft-small、dpo-small。模型每步自由生成工具名，环境执行后返回下一条观察。完整任务从 750 个保留任务中按种子 44 抽取 100 个，每个任务最多 7 步。

| 版本 | 成对动作胜率 | 自由生成完成数 | 正确动作数 |
| --- | ---: | ---: | ---: |
| 小模型原始权重 | 59/100 | 0/100 | 59/700 |
| SFT 200 步 | 100/100 | 100/100 | 351/351 |
| DPO 100 步 | 100/100 | 100/100 | 351/351 |

原模型输出的动作名均有效，连续执行时会重复选错。监督微调后的策略学会了在合成场景中按顺序调用工具。DPO 在这组任务上与 SFT 持平。训练环境使用有限的预算、兼容性和商品状态模板，真实商品快照和网页对话分别评估。

```powershell
python -m aislepilot.training.rollout data/processed/models/Qwen3-0.6B data/processed/phase2-dataset data/processed/rollout-sft-small.json --adapter data/processed/sft-small
```

### 并行训练实验

`python -m aislepilot.training.distributed data/processed/ddp` 用 CPU 和 Gloo 对照相同全局批次的单进程更新与双进程数据并行。每步 128 个观察，20 步，中途保存并读取模型与优化器。最大参数差为 1.19 × 10⁻⁷。单进程计时 0.870 秒，双进程主进程计时 0.894 秒，均包含初始化与读写。进程启动时间另计。模型副本、梯度和优化器分片的多卡测试需要多张显卡，本次使用单张显卡。

### 4 位微调

训练环境为 PyTorch 2.8.0+cu128、bitsandbytes 0.51.0，NF4 双重量化，计算类型 bfloat16，LoRA 秩 8，更新 q_proj 和 v_proj。训练采用逐步动作标签和梯度检查点。成对胜率用同一批 100 对样本，完整任务使用种子 44 的同一组 100 个模拟任务。显存取 PyTorch 的峰值已分配内存。

| 0.6B 版本 | 成对胜率 | 完成任务 | 正确动作 | 显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| NF4 基础模型 | 49% | 0/100 | 0/700 | — |
| SFT 200 步 | 86% | 19/100 | 126/328 | 1,108 MiB |
| 再做 DPO 100 步 | 90% | 19/100 | 151/336 | 1,108 MiB |
| SFT 800 步 | 100% | 100/100 | 351/351 | 1,108 MiB |
| 再做 DPO 100 步 | 100% | 100/100 | 351/351 | 1,108 MiB |

200 步的适配器会把 verified 状态作为动作名输出，导致环境提前结束。800 步试验使用了相同的评价集，结果用于调整训练规模。下一轮需要新增保留场景检查迁移效果。使用 `training.finetune` 和 `training.rollout` 时都传入 `--qlora` 可按相同的 NF4 配置加载。

### Qwen3-14B 离线训练

使用 Qwen3-14B 权重版本 `40c069824f4251a91eefaf281ebe4c544efd3e18`，8 个分片按权重清单核验 SHA-256。4 步试跑的显存峰值为 13,945 MiB，随后按 200 步监督微调、100 步偏好训练执行。所有版本在相同的 100 对动作和 100 个模拟任务上评估。自由生成采用贪心解码，每次最多 10 个 token，批量为 8。

| 14B 版本 | 成对胜率 | 完成任务 | 正确动作 | 训练用时 |
| --- | ---: | ---: | ---: | ---: |
| NF4 基础模型 | 68% | 0/100 | 67/700 | — |
| SFT 200 步 | 100% | 97/100 | 342/360 | 254.84 秒 |
| 再做 DPO 100 步 | 100% | 85/100 | 306/393 | 296.33 秒 |

两个适配器的训练峰值都是 13,945 MiB。失败的 3 个和 15 个任务都在兼容性字段缺失时直接调用 verify_constraints，正确动作是先 get_product。下一轮可增加“未查详情”和“查完详情”两个状态的配对样本，采用新保留任务核对补查率。当前网页运行通用 qwen3:14b。适配器训练目标是输出六种模拟动作中的一种。

```powershell
python -m aislepilot.training.finetune data/processed/models/Qwen3-14B data/processed/phase2-dataset data/processed/sft-14b-nf4 --steps 200 --eval-steps 100 --qlora
python -m aislepilot.training.finetune data/processed/models/Qwen3-14B data/processed/phase2-dataset data/processed/dpo-14b-nf4 --sft data/processed/sft-14b-nf4 --steps 100 --eval-steps 100 --qlora
python -m aislepilot.training.rollout data/processed/models/Qwen3-14B data/processed/phase2-dataset data/processed/rollout-sft-14b-nf4.json --adapter data/processed/sft-14b-nf4 --batch 8 --qlora
```
