"""Typed function tools exposed to the model."""

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import ValidationError

from aislepilot.schemas.catalog import ContractModel
from aislepilot.schemas.chat import ToolCall, ToolResult, ToolSpec


class Tool[Args: ContractModel]:
    def __init__(
        self,
        name: str,
        description: str,
        schema: type[Args],
        handler: Callable[[Args], Awaitable[dict[str, Any]]],
    ) -> None:
        self.schema = schema
        self.handler = handler
        self.spec = ToolSpec(
            name=name, description=description, parameters=schema.model_json_schema()
        )

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            args = self.schema.model_validate(call.arguments, strict=True)
        except ValidationError as exc:
            issues = [{"field": e["loc"], "message": e["msg"]} for e in exc.errors()[:4]]
            return ToolResult(
                name=call.name, call_id=call.call_id, content={"errors": issues}, is_error=True
            )
        content = await self.handler(args)
        return ToolResult(
            name=call.name, call_id=call.call_id, content=content, is_error="error" in content
        )


class ToolRegistry:
    """Allow only registered actions with validated arguments."""

    def __init__(self, *tools: Tool):
        self.tools = {tool.spec.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("Duplicate tool name")

    @property
    def specs(self):
        return [tool.spec for tool in self.tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        if call.name not in self.tools:
            return ToolResult(
                name=call.name,
                call_id=call.call_id,
                content={"error": "Unknown tool"},
                is_error=True,
            )
        return await self.tools[call.name].execute(call)
