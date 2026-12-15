# AislePilot 第三阶段

## 一轮购物对话

1. `agent/routing.py` 识别明确的筛选修改。其余消息交给本地千问。模型返回动作、查询词和引用原话的条件变化。
2. `agent/semantics.py` 按子句识别要求、排除、偏好和撤销。相反的硬要求触发一次单项追问，用户回答后更新这一项。条件保留原话、轮次和优先级。切换购买目标时清理旧条件和批次。
3. `tools/product_search.py` 核对品类、价格、评分、明确属性和已展示款式。`agent/planner.py` 在调用额度内翻页、去除软条件词或补查详情。详情必须匹配原商品 ID、数据集和记录号。缺币种时保留预算和评分，询问用户是否按用途浏览。
4. `agent/ranking.py` 对通过核验的商品按用途和偏好排序。用户明确要求按价格或评分排序时保留原顺序。
5. `agent/claims.py` 将推荐理由按中文标点分句，核对当前商品的标题和详情片段。已识别的规格和单位需要在同一片段中出现。重量比较支持克、千克和盎司，跳过包装和充电盒。引用事件包含商品身份、字段、片段和对应分句。规则只覆盖已列出的表达，主观体验仍需抽查。

## 评测结果

2026-12-15 在本机使用 Ollama 的 `qwen3:14b` 和本地 AisleRank。任务由 10 个品类、10 组行为和 5 组说法组合生成。按说法划分为开发 300、验证 100、留出 100。各组共享商品品类及部分追问。真实推理使用合成对话，未采集用户聊天。

| 范围 | 运行结果 |
|---|---|
| 旧版状态回归 | 200 / 200 |
| 新版状态回归 | 385 / 500 提高至 500 / 500。预置动作和品类，只检查状态更新 |
| 同一批开发样本，30 个任务共 69 轮 | 基线 18 / 30，第一版 23 / 30。计入配件、跨批比较、换批出卡、来源和筛选检查 |
| 这一批的耗时与调用 | 每轮 P50 从 5605 毫秒降至 4532 毫秒，P95 从 10859 毫秒降至 7674 毫秒。模型调用 81 → 60，商品工具调用 118 → 123 |
| 第一版留出抽样 | 6 / 10。3 个任务出现配件，1 个预算受限的任务没有换批出卡 |
| 网关回放 | 9 轮共 6 项通过，包括耳机佩戴、换批、历史比较、带麦、中文金额和通勤排除头戴式 |
| 预算追加回放 | 4 轮。预算 152 美元，评分至少 4 分，换批时保持限制，确认按用途浏览后返回 3 件商品 |

第一版开发样本 45 轮有卡片，基线 46 轮有卡片。两次各有 15 轮处于缺币种待确认状态。开发样本剩余 7 个失败任务中，4 个出现配件，3 个因预算受限未换批出卡。计分时保留后者的失败记录。用户同意按用途浏览后才展示缺币种的商品。

新增配件过滤后，重新运行开发集 4 个、留出集 3 个配件失败任务，7 / 7 通过。共 32 轮，31 轮展示商品，1 轮提示缺币种。核对了商品标题，保留附带清洗工具的化妆刷套装，过滤单独售卖的清洗垫、收纳架、洗发刷和咖啡机收纳包。这 3 个留出任务已用于定位问题，后续归入回归检查。以上复测为针对性复测，尚未在最终版本重新跑完原抽样。

对照期间训练和推理共享显卡。抽样每组说法只覆盖 10 个品类与行为组合。完整 500 个任务的千问推理、逐条人工体验评分仍待完成。

## 图片与模型实验

- 本机 RTX 5060 Ti 使用 ONNX Runtime 的 CUDA 提供程序和 CLIP。首图按 SHA-256 缓存。索引含 453 条图片与标题记录、452 张不同图片，最后一次抓取有 1 项失败。185 条品类疑点进入复核。附带 13 条耳机图片标注。每个品类和模型版本先在校准集寻找阈值，再独立验证。两组各需至少 25 个达到阈值的标注且精度至少 98%。这是本轮实验的启用条件，当前自动剔除数为 0。
- 重排采用 12 对标注商品，正反两个输入顺序都正确才计分。词项排序开发 4 / 6、验证 5 / 6。向量和向量加交叉编码器均为开发 6 / 6、验证 5 / 6。默认保留词项排序。英文自然语言推断离线测试 12 / 12，中文导购继续使用分句规则。
- Qwen3 0.6B 训练集 89 条，验证集 62 条，取固定 60 对比较优选答案的得分。基础模型 56.7%，192 步 SFT 后 53.3%，再做 128 步 DPO 后 46.7%。新适配器保留在本地实验目录。训练只使用开发集纠错、合成工具轨迹和训练用证据样例。本轮未重新训练 14B。
- 另用 Ollama 原版 0.6B 负责需求和恢复动作，14B 生成导购。10 个开发任务中通过 7 个，模型调用 30 次，其中恢复动作 11 次。同组第一版 14B 共调用 19 次，其中恢复动作 3 次。路由测试与网关回放有并发。默认模型保持 14B。

## 复测

在 AislePilot 目录执行。推理运行将代码摘要和任务清单写入 `run.json`。同一目录可继续相同配置的任务。基础检查在 `report.md`，合并分组条件、换批、比较和配件检查的结果在 `quality.json`。

```powershell
python -m pytest -q tests
python -m aislepilot.evaluation.shopping_cases data/processed/legacy.json
python -m aislepilot.evaluation.phase3 data/processed/state
python -m aislepilot.evaluation.phase3 data/processed/live-dev --mode live --split dev --sample
python -m aislepilot.evaluation.phase3 data/processed/live-dev --mode report
python -m aislepilot.evaluation.phase3 data/processed/live-validation --mode live --split validation --sample
python -m aislepilot.evaluation.shopping_web data/processed/web.jsonl
```

`--sample` 每组说法选 10 个任务，去掉该选项执行整个分区。`--style 0` 只选第一组说法。设置 `PILOT_ROUTER_MODEL=qwen3:0.6b` 可以复测路由。

图片索引使用 `visual` 或 `visual-gpu` 可选依赖，GPU 环境需 CUDA 版 PyTorch。将 Xenova 的 `clip-vit-base-patch32`、`all-MiniLM-L6-v2`、`ms-marco-MiniLM-L-6-v2` 和 `nli-deberta-v3-xsmall` 分别放入 `data/processed/models` 下的同名目录，保留 `tokenizer.json`、`config.json`、`onnx/model_quantized.onnx`。图片命令默认读取随包标注，使用 `--annotations` 指定完整标注集。加 `--scan` 可继续读取原始商品元数据。

```powershell
python -m aislepilot.evaluation.visual_index data/processed/live-dev/traces.jsonl --limit 256 --cuda
python -m aislepilot.evaluation.benchmarks data/processed/benchmarks.json
```

运行时设置 `PILOT_RERANK=dense` 和 `PILOT_EMBEDDING_DIR` 启用向量打分。使用 `hybrid` 并指定 `PILOT_CROSS_ENCODER_DIR` 增加交叉编码器。两个目录变量也用于详情片段检索。

训练使用 `finetune` 可选依赖、本地 Qwen3-0.6B 权重和改动前的开发、验证失败记录。基线保存在本机 `data/processed/p3-before/state.json`，模型、图片和运行记录保存在 Git 工作树的忽略目录。

```powershell
python -m aislepilot.training.quality data/processed/p3-before/state.json data/processed/train-next
python -m aislepilot.training.finetune data/processed/models/Qwen3-0.6B data/processed/train-next data/processed/sft-next --steps 192 --eval-steps 60
python -m aislepilot.training.finetune data/processed/models/Qwen3-0.6B data/processed/train-next data/processed/dpo-next --steps 128 --eval-steps 60 --sft data/processed/sft-next
```
