import asyncio
import os
from uuid import uuid4

import pytest

from aislepilot.memory.backend import restore, snapshot
from aislepilot.memory.store import SessionStore


def test_snapshot(tmp_path):
    a, b = map(str, (tmp_path / "a", tmp_path / "b"))
    for path in (a, b):
        SessionStore(path=path)
    store = SessionStore(path=a)
    state = store.read("visitor", "session")
    state.preferences = ["wired"]
    store.save(state, True)
    store.checkpoint("visitor", "session", "key", {"action": "clarify"})
    restore(b, snapshot(a))
    assert snapshot(a) == snapshot(b)
    with pytest.raises(ValueError):
        restore(b, snapshot(a))


@pytest.mark.skipif(not os.getenv("TEST_PILOT_DSN"), reason="PostgreSQL")
def test_shared():
    visitor = uuid4().hex
    a, b = [SessionStore(path=os.environ["TEST_PILOT_DSN"]) for _ in range(2)]

    async def change(store):
        async with store.conversation("sid", visitor) as state:
            await asyncio.sleep(0.02)
            state.turn += 1
            state.receipts["key"] = {"turn": state.turn}

    async def run():
        await asyncio.gather(change(a), change(b))

    asyncio.run(run())
    assert b.read(visitor, "sid").receipts["key"]["turn"] == 2
    assert not a.read(visitor + "2", "sid").receipts


def test_compression_preserves_constraints(tmp_path):
    from aislepilot.memory.store import Constraint, ProductRef
    from aislepilot.schemas.chat import ConversationMessage

    store = SessionStore(path=str(tmp_path / "long"))

    async def conversation():
        async with store.conversation("sid", "user") as state:
            state.goal.max_price = 75
            state.goal.currency = "USD"
            state.goal.conditions = [Constraint(kind="require", value="wireless", quote="无线")]
            state.batches = [
                [ProductRef(product_id="p", dataset="catalog", record_id="1", title="item")]
            ]
            state.pending_question = "用在哪里？"
            state.messages = [
                ConversationMessage(role="user", content=f"第{i}轮") for i in range(80)
            ]
        async with store.conversation("sid", "user") as state:
            assert len(state.messages) == 6 and "第73轮" in state.summary
            assert state.pending_question == "用在哪里？" and state.batches[0][0].record_id == "1"
            assert state.goal.max_price == 75 and state.goal.conditions[0].kind == "require"

    asyncio.run(conversation())
