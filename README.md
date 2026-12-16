# AislePilot

AislePilot 使用本地 Qwen 理解购物需求，按需调用 AisleRank 搜索和详情接口，返回购物建议和商品卡片。

[第三阶段记录](docs/phase3.md)介绍多轮条件、商品核验、图片索引、重排和本地模型实验。

## 本地启动

先按[本地 Qwen 说明](docs/qwen-local.md)准备 Ollama 和模型，启动 AisleRank。在 AisleAI 根目录运行以下命令。

```powershell
. ./scripts/activate-dev.ps1
uv pip install --python .venv/Scripts/python.exe --system-certs -e './AisleRank[dev]' -e './AislePilot[dev]'
cd AislePilot
python -m uvicorn aislepilot.main:app --host 127.0.0.1 --port 8002
```

单独使用本仓库时，在 Python 3.12 或更高版本的虚拟环境中运行 `python -m pip install -e '.[dev]'`，再执行上面的 uvicorn 命令。

服务提供 [健康检查](http://127.0.0.1:8002/healthz) 和 [API 文档](http://127.0.0.1:8002/docs)。网页购物助手通过 Go 网关访问 `POST /api/pilot/v1/chat`。

## 对话

向 `POST /v1/chat` 发送一轮需求。

```json
{"message":"找一把 100 美元以内、评分至少 4 分的木吉他"}
```

响应中的 `reply` 用于展示建议，`products` 由商品工具提供，`trace_id` 对应响应头 `X-Request-ID`。追问时传入上轮返回的 `session_id`，例如“第二把适合新手吗？”或“预算改成 80 美元”。新对话省略该字段。

每个会话记录最近三轮消息、结构化购物目标、待答问题、预算状态和最近的候选列表。网页通过 `X-Aisle-Visitor` 传入浏览器生成的 UUID，服务用访客 ID 和会话 ID 组合读取 SQLite 记录。未传访客 ID 的请求共享一个容量为 128 的进程内会话缓存。开发时使用单个 worker。

同一访客可跨会话使用“记住偏好：轻便”“查看购物偏好”“忘记偏好：轻便”“清空购物偏好”。最多保留 20 条，每条最多 160 字。当前要求优先于已存偏好。访客 ID 用于区分本地浏览器，账号认证由部署环境提供。

## 流式回复

`POST /v1/chat` 默认返回 JSON。发送 `Accept: text/event-stream` 或调用 `POST /v1/chat/stream` 可接收 SSE。网页复用购物页原有对话入口。事件按以下顺序返回。

| 事件 | 数据 |
| --- | --- |
| status | 当前购物步骤的 text |
| delta | 增量 text。普通建议和追问按片段发送，商品建议核验后发送 |
| products | 商品列表 items |
| done | 最终 reply、session_id、trace_id、warnings |
| error | message、trace_id，结束当前回复 |

流式请求在连接建立后通过 error 事件报告上游错误。中断会取消正在执行的任务。

## 预算与接口状态

筛选预算时要求价格和币种匹配。Rank 对指定的 Amazon 历史价格返回 `currency_assumed=true` 时，助手按 USD 筛选，并在预算和排序回复中标注该假设。其他缺少币种的商品会触发按用途浏览的询问。用户同意后，卡片展示历史价格和币种状态。修改预算会恢复严格筛选。

| HTTP 状态 | 含义 |
| --- | --- |
| 200 | JSON 对话成功或建立 SSE 连接 |
| 422 | 请求格式错误 |
| 502 | 上游响应异常 |
| 503 | 模型或商品服务不可用 |
| 504 | 对话或商品查询超时 |

## 配置和实现

[对话优化与训练实测](docs/phase2.md)介绍快速路由、商品证据、MCP、偏好接口、重试和评估命令。

从启动目录的 `.env` 读取配置，进程环境变量优先。默认值见 [.env.example](.env.example)。本机直连 Rank 使用 `PILOT_RANK_BASE_URL=http://127.0.0.1:8001`。经带签名的网关访问 Rank 时可设置为网关的 `/api/rank` 地址。

[执行流程](docs/learning-tasks.md)介绍模型、工具、会话和 Agent 循环。[本地实测](docs/pilot-results.md)记录基线、候选版与修复复测。[评估和训练](docs/evaluation.md)给出固定任务、回放、评论索引、检索配置和离线训练命令。[开发指南](AislePilot.md)记录完整规划。
