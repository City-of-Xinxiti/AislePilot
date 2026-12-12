"""Tool extension point. Registry, whitelist, and argument validation are B-02 tasks."""

from typing import Protocol

from aislepilot.schemas.chat import ToolCall, ToolResult, ToolSpec


class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    async def execute(self, call: ToolCall) -> ToolResult: ...
