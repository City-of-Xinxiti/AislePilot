"""Bounded, process-local shopping conversations."""

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from pydantic import Field

from aislepilot.schemas.catalog import ContractModel, Currency, NonEmptyText, Price, Product
from aislepilot.schemas.chat import ConversationMessage


class ShoppingGoal(ContractModel):
    brief: str = ""
    query: str = ""
    max_price: Price | None = None
    currency: Currency | None = None
    min_rating: float | None = Field(default=None, ge=1, le=5)
    sort: Literal["relevance", "price_asc", "rating_desc"] = "relevance"
    budget_mode: Literal["strict", "offer", "by_use"] = "strict"


class SessionState(ContractModel):
    session_id: NonEmptyText
    messages: list[ConversationMessage] = Field(default_factory=list)
    goal: ShoppingGoal = Field(default_factory=ShoppingGoal)
    pending_question: str = ""
    products: list[Product] = Field(default_factory=list)


class SessionStore:
    def __init__(self, capacity: int = 128) -> None:
        self.capacity = capacity
        self.sessions: OrderedDict[str, SessionState] = OrderedDict()
        self.locks = [asyncio.Lock() for _ in range(64)]

    @asynccontextmanager
    async def conversation(self, session_id: str | None):
        """Serialize updates and publish the turn only after a successful reply."""
        key = session_id or uuid4().hex
        async with self.locks[hash(key) % len(self.locks)]:
            saved = self.sessions.get(key)
            state = saved.model_copy(deep=True) if saved else SessionState(session_id=key)
            yield state
            state.messages = state.messages[-6:]
            self.sessions[key] = state
            self.sessions.move_to_end(key)
            if len(self.sessions) > self.capacity:
                self.sessions.popitem(last=False)
