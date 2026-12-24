"""Ollama chat adapter for local Qwen models."""

import json
from collections.abc import Sequence
from uuid import uuid4

import httpx
from pydantic import BaseModel, ValidationError

from aislepilot.config import Settings
from aislepilot.events import emit
from aislepilot.safety import CONTACT, public
from aislepilot.schemas.chat import ConversationMessage, ModelTurn, ToolCall, ToolSpec


class OllamaModelClient:
    def __init__(self, settings: Settings) -> None:
        self.base_url = str(settings.ollama_base_url).rstrip("/")
        self.model_name = settings.model_name
        self.keep_alive = settings.keep_alive
        self.router_model = settings.router_model
        self.timeout_seconds = settings.model_timeout_seconds

    async def structured[T: BaseModel](
        self, messages: Sequence[ConversationMessage], schema: type[T]
    ) -> T:
        shape = schema.model_json_schema()
        prompt = "请按以下 JSON Schema 输出对象。\n" + json.dumps(shape, ensure_ascii=False)
        if messages and messages[0].role == "system":
            prompt = (messages[0].content or "") + "\n" + prompt
            messages = messages[1:]
        turn = await self._chat(
            [ConversationMessage(role="system", content=prompt), *messages],
            {
                "format": shape,
                "model": self.router_model
                if self.router_model and schema.__name__ in ("Decision", "NextStep")
                else self.model_name,
            },
        )
        try:
            return schema.model_validate_json(turn.content or "", strict=True)
        except ValidationError as exc:
            raise httpx.DecodingError("Invalid structured model response") from exc

    async def generate(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn:
        return await self._chat(messages, {"tools": [self._tool_payload(t) for t in tools]})

    async def stream_answer(self, messages):
        payload = {
            "model": self.model_name,
            "keep_alive": self.keep_alive,
            "stream": True,
            "think": False,
            "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": 768},
            "messages": [self._message_payload(m) for m in messages],
        }
        pieces = []
        emit("model_call", model=payload["model"])
        async with httpx.AsyncClient(timeout=self.timeout_seconds, trust_env=False) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        text = data["message"]["content"]
                        if not isinstance(text, str):
                            raise ValueError
                    except (KeyError, TypeError, ValueError) as exc:
                        raise httpx.DecodingError("Invalid stream event") from exc
                    if text:
                        for mark in ("？", "?"):
                            if mark in text:
                                text = text.split(mark, 1)[0] + mark
                        text = text.replace("*", "")
                        pieces.append(text)

                    if data.get("done"):
                        if data.get("done_reason") == "length":
                            break
                        emit(
                            "usage",
                            prompt=data.get("prompt_eval_count"),
                            completion=data.get("eval_count"),
                        )
                        break
                    if text.endswith(("?", "？")):
                        break
                else:
                    raise httpx.DecodingError("Incomplete stream")
                if pieces:
                    answer = public("".join(pieces))
                    emit("delta", text=answer)
                    return answer
        raise httpx.DecodingError("Incomplete stream")

    async def _chat(self, messages: Sequence[ConversationMessage], options: dict) -> ModelTurn:
        payload = {
            "model": self.model_name,
            "keep_alive": self.keep_alive,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": 768},
            "messages": [self._message_payload(message) for message in messages],
            **options,
        }
        emit("model_call", model=payload["model"])
        async with httpx.AsyncClient(timeout=self.timeout_seconds, trust_env=False) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()

        try:
            data = response.json()
            message = data["message"]
            emit("usage", prompt=data.get("prompt_eval_count"), completion=data.get("eval_count"))
            calls = [
                ToolCall(
                    call_id=call.get("id") or str(uuid4()),
                    name=call["function"]["name"],
                    arguments=call["function"].get("arguments", {}),
                )
                for call in message.get("tool_calls") or []
            ]
            turn = ModelTurn(content=message.get("content"), tool_calls=calls)
            if data.get("done_reason") == "length" or not (calls or (turn.content or "").strip()):
                raise ValueError("Incomplete model turn")
            return turn
        except (AttributeError, TypeError, KeyError, ValueError) as exc:
            raise httpx.DecodingError("Invalid model response") from exc

    @staticmethod
    def _message_payload(message: ConversationMessage) -> dict[str, object]:
        payload: dict[str, object] = {"role": message.role}
        if message.content is not None:
            payload["content"] = CONTACT.sub("【已隐藏】", message.content)
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in message.tool_calls
            ]
        if message.tool_name is not None:
            payload["tool_name"] = message.tool_name
        return payload

    @staticmethod
    def _tool_payload(tool: ToolSpec) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
