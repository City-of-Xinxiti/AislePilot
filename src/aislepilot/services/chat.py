"""Compose a local shopping conversation."""

import asyncio

from aislepilot.agent.loop import AgentLoop
from aislepilot.config import Settings
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionStore
from aislepilot.models.provider import OllamaModelClient
from aislepilot.schemas.chat import ChatRequest, ChatResponse


class ChatService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = SessionStore(
            path=settings.database_path if settings.environment != "test" else None
        )
        self.agent = AgentLoop(
            OllamaModelClient(settings),
            RankClient(str(settings.rank_base_url), settings.tool_timeout_seconds),
            settings,
        )

    async def reply(self, request: ChatRequest, visitor: str | None = None) -> ChatResponse:
        async with asyncio.timeout(self.settings.model_timeout_seconds):
            async with self.store.conversation(request.session_id, visitor) as state:
                if visitor and self.store.path:
                    message = request.message
                    answer = None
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
                    if answer:
                        return ChatResponse(session_id=state.session_id, reply=answer)
                return await self.agent.run(request, state)
