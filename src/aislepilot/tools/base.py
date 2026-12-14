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
