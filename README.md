# AislePilot

Agentic Commerce & Shopping Intelligence Platform。当前为学习用服务骨架，模型适配、工具调用、Agent 循环、记忆和评估留给学习者完成。

## 在 AisleAI 工作区启动

在主仓库根目录加载环境并安装两个本地包（首次执行，以及重建环境后执行）：

```powershell
. ./scripts/activate-dev.ps1
uv pip install --python .venv/Scripts/python.exe --system-certs -e './AisleRank[dev]' -e './AislePilot[dev]'
cd AislePilot
python -m uvicorn aislepilot.main:app --host 127.0.0.1 --port 8002 --reload
```

- 健康检查：<http://127.0.0.1:8002/healthz>
- 接口文档：<http://127.0.0.1:8002/docs>
- 对话入口：`POST /v1/chat`，JSON 为 `{"message":"Find headphones"}`，可带 `session_id`。

健康检查返回 200；合法对话请求当前返回 501，不会生成假回答；格式错误返回 422。无需 API Key、模型服务或在线的 AisleRank 就能启动骨架。

## 单独克隆本仓库时

在 AislePilot 目录执行，使用自己的虚拟环境：

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e '.[dev]'
./.venv/Scripts/python.exe -m uvicorn aislepilot.main:app --host 127.0.0.1 --port 8002 --reload
```

Linux/macOS 对应解释器路径为 `.venv/bin/python`。Python 要求 3.12 或以上；AisleAI 工作区依赖锁定位于 `environment/requirements.lock`，单仓库安装依赖范围见本仓库 `pyproject.toml`。

## 配置与目录

可将 `.env.example` 复制为本目录的 `.env` 后修改。配置以 `PILOT_` 开头；进程环境变量优先于 `.env`。`.env` 按启动时的当前目录读取，因此建议从本仓库目录启动。密钥使用 `SecretStr` 字段且不会写入请求日志。

`PILOT_RANK_BASE_URL`、模型配置、工具调用次数和超时目前都是预留配置，不代表已接通模型、Rank 或实现调用限制。

```text
src/aislepilot/
├── main.py / config.py / http.py  # 应用、配置、日志、错误
├── api/                          # 对话 HTTP 入口
├── schemas/                      # 消息、工具、回复与商品契约
├── services/                     # 对话接线位置，当前返回未实现
├── models/                       # TODO：模型 API 或本地适配器
├── tools/                        # TODO：工具定义、注册、校验和执行
├── agent/                        # TODO：Prompt、执行循环与终止
├── integrations/                 # TODO：AisleRank HTTP 适配
├── memory/                       # TODO：会话存储与约束更新
└── evaluation/                   # TODO：固定任务、轨迹和评估
```

先阅读 [学习任务](docs/learning-tasks.md)，从 `models/provider.py:ApiModelClient.generate()` 开始，再完成商品工具与 Agent Loop，最后接到 `services/chat.py`。原始详细规格见 [AislePilot.md](AislePilot.md)。当前没有为你选择模型供应商、编写 Prompt、实现工具执行或任何训练算法。

## 验证骨架

在已加载 AisleAI 环境的终端进入本仓库执行：

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

单独虚拟环境使用上述 `.venv` 解释器执行 `-m pytest` / `-m ruff`。这些检查只验证 HTTP 外壳与契约，不代表真实模型、Agent 或评估能力完成。
