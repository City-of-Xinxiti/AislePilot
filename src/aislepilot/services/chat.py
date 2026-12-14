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
        self.store = SessionStore()
        self.agent = AgentLoop(
            OllamaModelClient(settings),
            RankClient(str(settings.rank_base_url), settings.tool_timeout_seconds),
            settings,
        )

    async def reply(self, request: ChatRequest) -> ChatResponse:
        async with asyncio.timeout(self.settings.model_timeout_seconds):
            async with self.store.conversation(request.session_id) as state:
                return await self.agent.run(request, state)
