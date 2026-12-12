"""B-01: choose one provider or local inference adapter and implement it here."""

from collections.abc import Sequence

from aislepilot.schemas.chat import ConversationMessage, ModelTurn, ToolSpec


class ApiModelClient:
    async def generate(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn:
        """TODO: authentication, provider request/response mapping, timeouts, and errors."""
        raise NotImplementedError("B-01: implement a model provider adapter")
