"""Conversation and tool contracts."""

from typing import Any, Literal

from pydantic import Field

from aislepilot.schemas.catalog import ContractModel, NonEmptyText, Product


class ChatRequest(ContractModel):
    message: NonEmptyText = Field(max_length=20000)
    session_id: NonEmptyText | None = Field(default=None, max_length=128)


class ChatResponse(ContractModel):
    session_id: NonEmptyText
    reply: NonEmptyText
    products: list[Product] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    request_id: NonEmptyText | None = None
    trace_id: str | None = None


class ToolSpec(ContractModel):
    name: NonEmptyText
    description: str
    parameters: dict[str, Any]


class ToolCall(ContractModel):
    call_id: NonEmptyText
    name: NonEmptyText
    arguments: dict[str, Any]


class ToolResult(ContractModel):
    call_id: NonEmptyText
    name: NonEmptyText
    content: dict[str, Any]
    is_error: bool = False


class ConversationMessage(ContractModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class ModelTurn(ContractModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
