"""Bounded and persistent shopping conversations."""

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, PrivateAttr

from aislepilot.memory.backend import connect, guard, shared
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
    conflicts: list[str] = Field(default_factory=list)
    conditions: list[Constraint] = Field(default_factory=list)
    inferences: list[str] = Field(default_factory=list)
    missing_information: str = ""
    brief: str = ""
    query: str = ""
    min_price: Price | None = None
    max_price: Price | None = None
    currency: Currency | None = None
    min_rating: float | None = Field(default=None, ge=1, le=5)
    sort: Literal["relevance", "price_asc", "rating_desc"] = "relevance"
    budget_mode: Literal["strict", "offer", "by_use"] = "strict"


class Preference(ContractModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    text: NonEmptyText = Field(max_length=160)
    source: Literal["chat", "user", "legacy"] = "chat"
    updated_at: int = Field(default_factory=lambda: int(time.time()))
    expires_at: int | None = None
    confidence: float = 1.0


class ProductRef(ContractModel):
    product_id: str
    title: str
    dataset: str
    record_id: str

    @classmethod
    def of(cls, p):
        return cls(
            product_id=p.product_id,
            title=p.title,
            dataset=p.source.dataset,
            record_id=p.source.record_id,
        )


class SessionState(ContractModel):
    last_activity: int | None = None
    session_id: NonEmptyText
    turn: int = 0
    visitor: str | None = None
    _catalog: str | None = PrivateAttr(default=None)
    _resume: dict | None = PrivateAttr(default=None)
    _checkpoint: dict | None = PrivateAttr(default=None)
    preferences: list[str] = Field(default_factory=list)
    recalled: list[str] | None = Field(default=None, exclude=True)
    records: list[Preference] = Field(default_factory=list)
    receipts: dict[str, dict] = Field(default_factory=dict)
    messages: list[ConversationMessage] = Field(default_factory=list)
    goal: ShoppingGoal = Field(default_factory=ShoppingGoal)
    summary: str = ""
    asked: list[str] = Field(default_factory=list)
    pending_question: str = ""
    batches: list[list[ProductRef]] = Field(default_factory=list)
    edits: list[dict] = Field(default_factory=list)
    products: list[Product] = Field(default_factory=list)

    @property
    def applicable_preferences(self):
        return self.preferences if self.recalled is None else self.recalled


class SessionStore:
    def __init__(self, capacity: int = 128, path: str | None = None) -> None:
        self.capacity = capacity
        self.path = path
        self.sessions = OrderedDict()
        self.locks = [asyncio.Lock() for _ in range(64)]
        if path:
            if not shared(path):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            with closing(connect(path)) as db, db:
                db.executescript("""
                CREATE TABLE IF NOT EXISTS chats(
                    owner TEXT, sid TEXT, state TEXT, PRIMARY KEY(owner,sid));
                CREATE TABLE IF NOT EXISTS checkpoints(
                    owner TEXT, sid TEXT, signature TEXT, saved INTEGER, plan TEXT, PRIMARY KEY(owner,sid));
                CREATE TABLE IF NOT EXISTS preferences(owner TEXT PRIMARY KEY, items TEXT);
                CREATE TABLE IF NOT EXISTS preference_metadata(owner TEXT PRIMARY KEY, records TEXT);
                """)

    def read(self, visitor, key):
        with closing(connect(self.path)) as db:
            item = db.execute(
                "SELECT state FROM chats WHERE owner=? AND sid=?", (visitor, key)
            ).fetchone()
            prefs = db.execute("SELECT items FROM preferences WHERE owner=?", (visitor,)).fetchone()
            meta = db.execute(
                "SELECT records FROM preference_metadata WHERE owner=?", (visitor,)
            ).fetchone()
        state = (
            SessionState.model_validate_json(item[0])
            if item
            else SessionState(session_id=key or uuid4().hex)
        )
        state.visitor = visitor
        state.records = (
            [Preference.model_validate(p) for p in json.loads(meta[0])]
            if meta
            else [
                Preference(
                    id=hashlib.sha256((visitor + t).encode()).hexdigest()[:32],
                    text=t,
                    source="legacy",
                    updated_at=0,
                )
                for t in (json.loads(prefs[0]) if prefs else [])
            ]
        )
        state.preferences = [
            r.text for r in state.records if r.expires_at is None or r.expires_at > time.time()
        ]
        return state

    def save(self, state, changed, *, prefs_only=False):
        with closing(connect(self.path)) as db, db:
            if not prefs_only:
                state.last_activity = int(time.time())
                db.execute(
                    "DELETE FROM checkpoints WHERE owner=? AND sid=?",
                    (state.visitor, state.session_id),
                )
                db.execute(
                    "INSERT INTO chats(owner,sid,state) VALUES (?,?,?) ON CONFLICT(owner,sid) DO UPDATE SET state=excluded.state",
                    (
                        state.visitor,
                        state.session_id,
                        state.model_dump_json(exclude={"preferences", "records"}),
                    ),
                )
            if changed:
                db.execute("DELETE FROM checkpoints WHERE owner=?", (state.visitor,))
                records = {r.text: r for r in state.records}
                data = [
                    (records.get(t) or Preference(text=t)).model_dump() for t in state.preferences
                ]
                db.execute(
                    "INSERT INTO preference_metadata VALUES (?,?) ON CONFLICT(owner) DO UPDATE SET records=excluded.records",
                    (state.visitor, json.dumps(data)),
                )
                db.execute(
                    "INSERT INTO preferences VALUES (?,?) ON CONFLICT(owner) DO UPDATE SET items=excluded.items",
                    (state.visitor, json.dumps(state.preferences)),
                )

    def restore(self, visitor, sid, signature):
        with closing(connect(self.path)) as db:
            item = db.execute(
                "SELECT plan FROM checkpoints WHERE owner=? AND sid=? AND signature=? AND saved>?",
                (visitor, sid, signature, int(time.time()) - 600),
            ).fetchone()
        return json.loads(item[0]) if item else None

    def checkpoint(self, visitor, sid, signature, plan):
        now = int(time.time())
        with closing(connect(self.path)) as db, db:
            db.execute("DELETE FROM checkpoints WHERE saved<=?", (now - 600,))
            db.execute(
                "INSERT INTO checkpoints VALUES(?,?,?,?,?) ON CONFLICT(owner,sid) DO UPDATE SET signature=excluded.signature,saved=excluded.saved,plan=excluded.plan",
                (visitor, sid, signature, now, json.dumps(plan)),
            )

    def _forget(self, visitor, sid):
        with closing(connect(self.path)) as db, db:
            db.execute("DELETE FROM checkpoints WHERE owner=? AND sid=?", (visitor, sid))
            db.execute("DELETE FROM chats WHERE owner=? AND sid=?", (visitor, sid))

    async def forget(self, visitor, sid):
        async with self.locks[hash(visitor) % len(self.locks)], guard(self.path, visitor):
            if self.path:
                await asyncio.to_thread(self._forget, visitor, sid)
            self.sessions.pop((visitor, sid), None)

    async def preferences_for(self, visitor, edit=None, remove=None):
        async with self.locks[hash(visitor) % len(self.locks)], guard(self.path, visitor):
            state = await asyncio.to_thread(self.read, visitor, None)
            rows = [r for r in state.records if r.text in state.preferences]
            dirty = len(rows) != len(state.records)
            if edit:
                previous = next((r for r in rows if r.id == edit.id), None)
                if edit.id and previous is None:
                    raise KeyError(edit.id)
                expires = previous.expires_at if previous else None
                if "ttl_days" in edit.model_fields_set:
                    expires = int(time.time()) + edit.ttl_days * 86400 if edit.ttl_days else None
                row = Preference(
                    id=edit.id or uuid4().hex, text=edit.text, source="user", expires_at=expires
                )
                rows = [r for r in rows if r.id != row.id and r.text != row.text][-19:] + [row]
            if remove:
                rows = [r for r in rows if r.id != remove]
            if dirty or edit or remove:
                state.records = rows
                state.preferences = [r.text for r in rows]
                await asyncio.to_thread(self.save, state, True, prefs_only=True)
            return rows

    @asynccontextmanager
    async def conversation(self, session_id: str | None, visitor: str | None = None):
        key = session_id or uuid4().hex
        owner = (visitor, key)
        async with self.locks[hash(visitor or key) % len(self.locks)], guard(self.path, visitor):
            if self.path and visitor:
                state = await asyncio.to_thread(self.read, visitor, key)
            else:
                saved = self.sessions.get(owner)
                state = saved.model_copy(deep=True) if saved else SessionState(session_id=key)
            state.visitor = visitor
            before = (
                [p.text for p in state.records]
                if self.path and visitor
                else list(state.preferences)
            )
            yield state
            if len(state.messages) > 6:
                state.summary = (
                    state.summary
                    + " "
                    + " ".join(
                        m.content[:140]
                        for m in state.messages[:-6]
                        if m.role == "user" and m.content
                    )
                )[-480:]
            state.messages = state.messages[-6:]
            if self.path and visitor:
                await asyncio.to_thread(self.save, state, before != state.preferences)
            else:
                self.sessions[owner] = state
                self.sessions.move_to_end(owner)
                if len(self.sessions) > self.capacity:
                    self.sessions.popitem(last=False)
