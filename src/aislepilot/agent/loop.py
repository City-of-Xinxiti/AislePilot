"""B-03: the agent loop is intentionally not implemented."""

from aislepilot.schemas.chat import ChatRequest, ChatResponse


class AgentLoop:
    async def run(self, request: ChatRequest) -> ChatResponse:
        """TODO: model turn, validated tool execution, observations, limits, grounding, termination."""
        raise NotImplementedError("B-03: implement the bounded Agent execution loop")
