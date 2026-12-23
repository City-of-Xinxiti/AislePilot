# AislePilot 评估与训练

在 AisleAI 根目录执行 `. ./scripts/activate-dev.ps1`，再执行 `Set-Location AislePilot`。默认模型为本地 Ollama 的 `qwen3:14b`，Rank 监听 8001。评估直接调用 Agent，前端实测步骤见主仓库的 `frontend/README.md`。

## 固定任务与回放

```powershell
python -m aislepilot.evaluation.runner data/processed/dev --split dev
python -m aislepilot.evaluation.runner data/processed/holdout --split holdout
python -m aislepilot.evaluation.runner data/processed/repeated --ids clarify-01 budget-01 constraint-01 --repeat 3
python -m aislepilot.evaluation.runner data/processed/all
python -m aislepilot.evaluation.runner data/processed/replay --snapshot data/processed/all
python -m aislepilot.evaluation.compare data/processed/all data/processed/replay
```

`evaluation/tasks.py` 固定 500 个任务，350 条开发、150 条验收。原有 100 条保留编号。澄清、搜索、修改、预算各 15 个，属性、详情、空结果、换题或无效序号各 10 个。原有 70 个开发任务与 30 个验收任务按分组内编号切分。新增口语、否定、撤销、换目标、配件、币种、对比、恢复八组各 50 条，按主场景和表达切分，部分商品主题跨组出现。每个任务独立开会话，连续轮次共享状态。评估使用模拟用户提问和真实商品工具。

- `run.json` 保存模型名、源码摘要、版本、配置、任务和重复次数。相同输入重新执行可续跑。更换源码、快照或配置时选新目录。
- `traces.jsonl` 每行是一次任务，包含预期、逐轮状态、模型调用、Rank 请求与观察、工具决策、引用和耗时。只采集评估任务。
- `summary.json` 和 `report.md` 提供分组通过率、失败轮次、调用数、P50 和 P95。全部轮次通过的任务计一次成功。每次成功成本使用所有运行的消耗除以成功数。模型返回的 token 用量按可用记录汇总。重复任务按结果是否变化统计。
- `--snapshot` 只回放 Rank。按工具名、位置参数和关键字参数精确查找首次成功的观察。新参数记为 `MissingObservation`。模型仍在本地生成回复。
- `comparison.md` 和 `comparison.json` 写入候选目录。按任务 ID 与重复序号配对，检查任务内容和目录版本。共用检查项衡量通过变化，早期轨迹缺少的引用字段和人工标签单独报告。对照时保持模型、目录、任务、并发和工具预算一致。

## 人工复核

自动评估检查动作、条件、币种、商品身份、追问数和引用位置等。引用检查核对每条记录的商品、来源、字段和原文片段。语义判断需要阅读用户原话、候选商品和引用。每轮的 `pending.jsonl` 条目含任务编号、重复序号、轮次、问题和回复。用相同的 id、run、turn 在 `reviews.jsonl` 填写三个布尔值，保留已有复核记录。

```json
{"id":"clarify-01","run":0,"turn":1,"factual":true,"useful":true,"repeated":false}
```

- factual 表示提到的商品、属性与具体资料相符，用户观点和规格有清楚区分。
- useful 表示回答推进了选购。首轮应给一个方向和理由，再问最影响选择的一个问题。价格缺币种时应保留预算，解释筛选受限并征求按用途浏览的意见。
- repeated 表示重复追问已经明确的条件。

执行 `python -m aislepilot.evaluation.runner data/processed/all --report` 从轨迹重算，已填写的标签进入对应任务的通过判断，待复核数量单列。编号从第 0 次、第 1 轮开始。示例只展示格式。

## 商品资料与评论

默认用查询词与商品片段的重合度检索。每个片段关联商品 ID、来源记录、字段、句序号与偏移。可选向量和交叉编码器从进程环境变量读取，模型目录包含 `tokenizer.json` 和 `onnx/model_quantized.onnx`。向量模型对词元表示做带掩码的池化与归一化，交叉编码器对查询和片段打分，取最后一列分数。使用 `.[retrieval]` 依赖。

```powershell
$env:PILOT_EMBEDDING_DIR = "../data/raw/multilingual"
$reviews = "../data/raw/amazon_reviews_2023/reviews"
python -m aislepilot.reviews data/processed/reviews-sample.db "$reviews/All_Beauty.jsonl" "$reviews/Appliances.jsonl" "$reviews/Musical_Instruments.jsonl" --limit 10000
$env:PILOT_REVIEWS_DB = "data/processed/reviews-sample.db"
```

可设置 `PILOT_CROSS_ENCODER_DIR` 启动交叉编码器。评论按 parent_asin 关联，规则识别六个英文主题的正负观点，保留分歧标记、文件名和行号。评论供选购比较使用，规格核验取标题、特性和描述。调整索引后重启服务加载配置。工具恢复默认使用结构化决策，设置 `PILOT_NATIVE_RECOVERY=true` 后启用受限的原生工具列表。

## 离线策略实验

[实验记录](offline-results.md)列出每种策略在模拟任务上的完成数、回报和训练种子。

```powershell
python -m aislepilot.training.lab data/processed/lab
```

使用 `.[lab]` 依赖和固定种子 42。生成 1,000 条模拟轨迹，按商品族与模板切分 800 条训练、200 条测试。每个任务有 3 件候选、预算、设备兼容信息和最多 7 步操作。训练和评估使用币种、候选数量、详情完整性、核验状态、预算区间五个特征。完成奖励 1，正确中间动作成本 0.04，错误动作成本 0.25，错误终止或耗尽步数奖励 −1。参考策略决定合法动作。

目录中保存 `train.jsonl`、`test.jsonl`、SFT、奖励和 DPO 模型参数及 `metrics.json`。对照包含随机策略、Transformer 分类器、成对奖励模型、低秩输出层 DPO、双策略仲裁、Q-learning、REINFORCE、Actor-Critic、PPO 与组内相对奖励策略。结果衡量模拟动作选择，真实语言理解和商品效果使用上面的固定任务。

### 因果模型、蒸馏与多次训练

```powershell
python -m aislepilot.training.experiments data/processed/experiments --seeds 42 43 44
```

`ShoppingEnv.reset(task_id, seed)` 用种子排列固定目录，`step(action)` 返回观察、奖励、终止、截断和奖励分项。提前提交错误答案会终止，超过 7 步会截断。

小型因果 Transformer 使用五个状态 token 预测一个动作，检查注意力掩码、保存与恢复，随后蒸馏为单层学生。按行量化权重用于 INT8 存储，推理时恢复浮点参数。教师和学生使用第一个种子，五种表格策略分别对所有种子重复训练。`experiments.json` 记录训练损失、任务完成数、回报标准差、参数文件大小与批量推理耗时。

## 本地千问适配器

使用 `.[finetune]` 依赖和本地 Hugging Face 格式的 Qwen3 权重目录。先运行 `python -m pytest tests/test_finetune.py -q`，该测试临时构建随机单层 Qwen3，验证两步 SFT、保存、恢复和两步 DPO。训练命令使用上节生成的数据。

```powershell
python -m aislepilot.training.finetune $env:QWEN_CHECKPOINT data/processed/lab data/processed/qwen-sft --steps 10
python -m aislepilot.training.finetune $env:QWEN_CHECKPOINT data/processed/lab data/processed/qwen-dpo --steps 10 --sft data/processed/qwen-sft
```

CUDA 环境可在两条命令中均追加 `--qlora`，以 NF4 加载底座。每步监督回答 token，DPO 使用更新前的 SFT 模型对偏好对计算参考分数。输出目录包含适配器和损失、步数、测试集成对准确率。训练只访问本地文件，Ollama 服务继续使用原推理模型。
