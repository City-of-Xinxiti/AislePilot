"""Bounded and persistent shopping conversations."""

import asyncio
import json
import sqlite3
from collections import OrderedDict
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from aislepilot.schemas.catalog import ContractModel, Currency, NonEmptyText, Price, Product
from aislepilot.schemas.chat import ConversationMessage


class Constraint(ContractModel):
    kind: Literal["require", "exclude", "prefer", "use", "environment", "remove"]
    value: NonEmptyText = Field(max_length=96)
    quote: NonEmptyText = Field(max_length=180)
    priority: int = Field(default=1, ge=1, le=5)
    turn: int = 0


class ShoppingGoal(ContractModel):
    category: str = ""
    intent: str = ""
    conditions: list[Constraint] = Field(default_factory=list)
    missing_information: str = ""
    brief: str = ""
    query: str = ""
    max_price: Price | None = None
    currency: Currency | None = None
    min_rating: float | None = Field(default=None, ge=1, le=5)
    sort: Literal["relevance", "price_asc", "rating_desc"] = "relevance"
    budget_mode: Literal["strict", "offer", "by_use"] = "strict"


class SessionState(ContractModel):
    session_id: NonEmptyText
    turn: int = 0
    visitor: str | None = None
    preferences: list[str] = Field(default_factory=list)
    messages: list[ConversationMessage] = Field(default_factory=list)
    goal: ShoppingGoal = Field(default_factory=ShoppingGoal)
    pending_question: str = ""
    products: list[Product] = Field(default_factory=list)


class SessionStore:
    def __init__(self, capacity: int = 128, path: str | None = None) -> None:
        self.capacity = capacity
        self.path = path
        self.sessions = OrderedDict()
        self.locks = [asyncio.Lock() for _ in range(64)]
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE IF NOT EXISTS chats(
                    owner TEXT, sid TEXT, state TEXT, PRIMARY KEY(owner,sid));
                CREATE TABLE IF NOT EXISTS preferences(owner TEXT PRIMARY KEY, items TEXT);
                """)

    def read(self, visitor, key):
        with closing(sqlite3.connect(self.path)) as db:
            item = db.execute(
                "SELECT state FROM chats WHERE owner=? AND sid=?", (visitor, key)
            ).fetchone()
            prefs = db.execute("SELECT items FROM preferences WHERE owner=?", (visitor,)).fetchone()
        state = SessionState.model_validate_json(item[0]) if item else SessionState(session_id=key)
        state.preferences = json.loads(prefs[0]) if prefs else []
        return state

    def save(self, state, changed):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO chats VALUES (?,?,?)",
                (state.visitor, state.session_id, state.model_dump_json(exclude={"preferences"})),
            )
            if changed:
                db.execute(
                    "INSERT OR REPLACE INTO preferences VALUES (?,?)",
                    (state.visitor, json.dumps(state.preferences)),
                )

    @asynccontextmanager
    async def conversation(self, session_id: str | None, visitor: str | None = None):
        key = session_id or uuid4().hex
        owner = (visitor, key)
        async with self.locks[hash(visitor or key) % len(self.locks)]:
            if self.path and visitor:
                state = await asyncio.to_thread(self.read, visitor, key)
            else:
                saved = self.sessions.get(owner)
                state = saved.model_copy(deep=True) if saved else SessionState(session_id=key)
            state.visitor = visitor
            before = list(state.preferences)
            yield state
            state.messages = state.messages[-6:]
            if self.path and visitor:
                await asyncio.to_thread(self.save, state, before != state.preferences)
            else:
                self.sessions[owner] = state
                self.sessions.move_to_end(owner)
                if len(self.sessions) > self.capacity:
                    self.sessions.popitem(last=False)
