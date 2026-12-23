"""Compose a local shopping conversation."""

import asyncio
import hashlib
import json
import time
from uuid import NAMESPACE_URL, uuid5

from fastapi import HTTPException

from aislepilot.agent.loop import AgentLoop
from aislepilot.config import Settings
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionStore
from aislepilot.models.provider import OllamaModelClient
from aislepilot.safety import public
from aislepilot.schemas.chat import ChatRequest, ChatResponse
from aislepilot.services.measure import measured


class ChatService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = SessionStore(
            path=settings.database_path if settings.environment != "test" else None
        )
        self.agent = AgentLoop(
            OllamaModelClient(settings),
            RankClient(
                str(settings.rank_base_url), settings.tool_timeout_seconds, settings.service_secret
            ),
            settings,
        )

    @measured
    async def reply(
        self, request: ChatRequest, visitor: str | None = None, key: str | None = None
    ) -> ChatResponse:
        async with asyncio.timeout(self.settings.model_timeout_seconds):
            sid = request.session_id
            if visitor and key and not sid:
                sid = uuid5(NAMESPACE_URL, visitor + "/" + key).hex
            async with self.store.conversation(sid, visitor) as state:
                digest = hashlib.sha256(request.message.encode()).hexdigest()
                if visitor and key and key in state.receipts:
                    record = state.receipts[key]
                    if record["digest"] != digest:
                        raise HTTPException(409, "请求编号已使用，请重新发送。")
                    return ChatResponse.model_validate(record["response"])
                answer = None
                if visitor and self.store.path:
                    message = request.message
                    if message.startswith("记住偏好：") and message[5:].strip():
                        pref = message[5:].strip()[:160]
                        state.preferences = [p for p in state.preferences if p != pref][-19:] + [
                            pref
                        ]
                        answer = f"已记住「{pref}」。"
                    elif message.startswith("忘记偏好："):
                        state.preferences = [
                            p for p in state.preferences if p != message[5:].strip()
                        ]
                        answer = "偏好已更新。"
                    elif message == "清空购物偏好":
                        state.preferences = []
                        answer = "购物偏好已清空。"
                    elif message == "查看购物偏好":
                        answer = "、".join(state.preferences) or "还没有保存购物偏好。"
                resume = bool(not answer and visitor and key and self.store.path)
                if resume:
                    signature = hashlib.sha256(
                        json.dumps([key, digest, state.turn, state.preferences]).encode()
                    ).hexdigest()
                    state._resume = await asyncio.to_thread(
                        self.store.restore, visitor, state.session_id, signature
                    )
                try:
                    response = (
                        ChatResponse(session_id=state.session_id, reply=answer)
                        if answer
                        else await self.agent.run(request, state)
                    )
                except (Exception, asyncio.CancelledError):
                    if resume and state._checkpoint:
                        await asyncio.to_thread(
                            self.store.checkpoint,
                            visitor,
                            state.session_id,
                            signature,
                            state._checkpoint,
                        )
                    raise
                response.reply = public(response.reply)
                if self.settings.service_secret and visitor and response.products:
                    response.request_id = await self.agent.rank.register(response, state._catalog)
                if key and visitor:
                    state.receipts[key] = {
                        "saved": int(time.time()),
                        "digest": digest,
                        "response": response.model_dump(mode="json"),
                    }
                    state.receipts = dict(list(state.receipts.items())[-4:])
                return response
