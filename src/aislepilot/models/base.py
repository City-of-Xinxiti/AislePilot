"""Model interface used by the shopping agent."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel

from aislepilot.schemas.chat import ConversationMessage, ModelTurn, ToolSpec


class ModelClient(Protocol):
    async def structured[T: BaseModel](
        self, messages: Sequence[ConversationMessage], schema: type[T]
    ) -> T: ...

    async def generate(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn: ...
