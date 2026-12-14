# AislePilot

AislePilot 使用本地 Qwen 理解购物需求，按需调用 AisleRank 搜索和详情接口，返回购物建议和商品卡片。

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

进程保留最近 128 个会话。每个会话记录最近三轮消息、购物目标、待回答的问题、预算筛选状态和已展示的商品。进程重启后清空会话。开发时使用单个 worker。

筛选预算时要求价格和币种匹配。如果匹配的商品缺少币种，助手会保留预算并询问是否先按用途浏览。用户同意后，卡片展示历史价格和币种状态。修改预算会恢复严格筛选。

| HTTP 状态 | 含义 |
| --- | --- |
| 200 | 对话成功，包括需求追问和空搜索结果 |
| 422 | 请求格式错误 |
| 502 | 上游响应异常或工具调用超出上限 |
| 503 | 模型或商品服务不可用 |
| 504 | 对话或商品查询超时 |

## 配置和实现

从启动目录的 `.env` 读取配置，进程环境变量优先。默认值见 [.env.example](.env.example)。本机直连 Rank 使用 `PILOT_RANK_BASE_URL=http://127.0.0.1:8001`。经带签名的网关访问 Rank 时可设置为网关的 `/api/rank` 地址。

[执行流程](docs/learning-tasks.md)介绍模型、工具、会话和 Agent 循环。[开发指南](AislePilot.md)记录完整规划。
