"""Application boundary. Wire the model, tools, memory, and loop after learning tasks."""

from aislepilot.config import Settings
from aislepilot.schemas.chat import ChatRequest, ChatResponse


class ChatService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def reply(self, request: ChatRequest) -> ChatResponse:
        """TODO B-01/02/03: compose the real agent and return a grounded response."""
        raise NotImplementedError("B-01/02/03: implement the model adapter, tools, and Agent loop")
