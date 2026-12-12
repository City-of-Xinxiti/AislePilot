"""B-06: define session state now; storage and multi-turn constraint updates come later."""

from typing import Any, Protocol

from pydantic import Field

from aislepilot.schemas.catalog import ContractModel, NonEmptyText
from aislepilot.schemas.chat import ConversationMessage


class SessionState(ContractModel):
    session_id: NonEmptyText
    messages: list[ConversationMessage] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)


class SessionStore(Protocol):
    async def load(self, session_id: str) -> SessionState | None: ...

    async def save(self, state: SessionState) -> None: ...
