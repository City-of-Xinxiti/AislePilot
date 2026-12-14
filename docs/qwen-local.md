# 本地 Qwen

从 [Ollama](https://ollama.com/download/windows) 安装并启动服务。PowerShell 下可以使用以下命令安装。

```powershell
winget install --id Ollama.Ollama --exact
```

在新终端下载 [Qwen3 14B](https://ollama.com/library/qwen3:14b)，模型文件约 9.3 GB。Ollama 在首次请求时将模型加载到内存或显存。

```powershell
ollama pull qwen3:14b
```

服务默认监听 `127.0.0.1:11434`。使用命令行运行服务时执行 `ollama serve`。AislePilot 使用 Ollama 的 [原生工具调用接口](https://docs.ollama.com/capabilities/tool-calling)，本地推理关闭思考输出，使用 8192 个 token 的上下文。

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| PILOT_OLLAMA_BASE_URL | http://127.0.0.1:11434 | Ollama 服务地址 |
| PILOT_MODEL_NAME | qwen3:14b | 本地模型标签 |
| PILOT_MODEL_TIMEOUT_SECONDS | 120 | 整轮对话时限，含加载和工具执行 |
| PILOT_TOOL_TIMEOUT_SECONDS | 10 | 单个商品工具时限 |
| PILOT_MAX_TOOL_CALLS | 5 | 每轮商品工具调用总数 |

切换型号时先用 `ollama pull` 下载对应标签，更新 `PILOT_MODEL_NAME` 并重启 Pilot。聊天请求的 Go 网关默认时限为 125 秒，浏览器为 130 秒。
