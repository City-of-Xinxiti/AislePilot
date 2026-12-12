"""B-01: provider-independent model interface; implement an adapter yourself."""

from collections.abc import Sequence
from typing import Protocol

from aislepilot.schemas.chat import ConversationMessage, ModelTurn, ToolSpec


class ModelClient(Protocol):
    async def generate(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn: ...
