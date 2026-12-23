import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from aislepilot.agent.planner import collect
from aislepilot.config import Settings
from aislepilot.evaluation.cases import Tape
from aislepilot.evaluation.tasks import extended
from aislepilot.integrations.identity import signature
from aislepilot.main import create_app
from aislepilot.memory.store import SessionState
from aislepilot.tools.access import Policy


def test_extra_cases():
    rows = extended()
    assert len({tuple(t["text"] for t in row["turns"]) for row in rows}) == 400
    assert len({row["group"] for row in rows}) == 8


def test_tape():
    tape = Tape([dict(name="stream_answer", args=[[]], kwargs={}, result="answer")])
    assert asyncio.run(tape.stream_answer([])) == "answer"
    with pytest.raises(ValueError):
        asyncio.run(tape.stream_answer([]))


def test_authorized_preferences(tmp_path):
    key = "a" * 32
    app = create_app(Settings(database_path=str(tmp_path / "store"), gateway_secret=key))
    path = "/v1/preferences"
    with TestClient(app) as client:
        assert client.get(path).status_code == 401
        ts = str(int(time.time()))
        headers = {
            "X-Aisle-User": "visitor",
            "X-Gateway-Request-ID": "id",
            "X-Aisle-Time": ts,
            "X-Aisle-Signature": signature(key, "GET", path, "", "visitor", ts, "id", b""),
        }
        response = client.get(path, headers=headers)
        assert response.status_code == 200 and response.headers["x-request-id"] == "id"


def test_tool_policy():
    calls = []

    async def lookup():
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("offline")
        return 1

    policy = Policy(2, 1)
    assert asyncio.run(policy.call("get_product", {}, lookup)) == 1
    with pytest.raises(httpx.DecodingError):
        asyncio.run(policy.call("get_product", {}, lookup))
    assert len(calls) == 2


@pytest.mark.parametrize(("mode", "pages"), [("rules", 1), ("beam", 2)])
def test_plan(mode, pages):
    state = SessionState(session_id="s")
    state.goal.query = "guitar"
    tools = SimpleNamespace(
        planner=mode,
        state=state,
        calls=[],
        remaining=5,
        has_more=True,
        rejected=[],
        status="found",
        preference_score=lambda p: 0,
    )

    async def search(**kwargs):
        page = kwargs["page"]
        tools.has_more = page == 1
        tools.calls.append(page)
        tools.remaining -= 1
        return [SimpleNamespace(features=[], average_rating=page * 2)]

    tools.search_products = search
    items = asyncio.run(
        collect(None, tools, SimpleNamespace(action="search_products", different_products=False))
    )
    assert len(tools.calls) == pages and items[0].average_rating == pages * 2


def test_record_and_replay(tmp_path):
    import json
    import sqlite3

    from aislepilot.agent.decision import Decision
    from aislepilot.agent.loop import AgentLoop
    from aislepilot.evaluation.capture import Recorder, plain
    from aislepilot.evaluation.cases import ingest, replay
    from aislepilot.events import sink
    from aislepilot.schemas.chat import ChatRequest, ModelTurn

    class Model:
        async def structured(self, *args):
            return Decision(action="clarify", brief="通勤", query="headphones")

        async def generate(self, *args):
            return ModelTurn(content="通勤想选哪种佩戴方式？")

    events, steps = [], []
    cfg = Settings(fast_path=False, clarification="model")
    state = SessionState(session_id="eval")
    request = ChatRequest(message="我想了解通勤耳机")
    token = sink.set(lambda name, data: steps.append(dict(name=name, **data)))
    try:
        result = asyncio.run(AgentLoop(Recorder(Model(), events), None, cfg).run(request, state))
    finally:
        sink.reset(token)
    row = dict(
        id="test",
        run=0,
        turns=[dict(text=request.message, actions=["clarify"], question=True)],
        results=[dict(events=events, steps=steps, reply=plain(result), goal=plain(state.goal))],
    )
    assert asyncio.run(replay(row, cfg)) == []
    row["turns"][0]["actions"] = ["get_product"]
    (tmp_path / "run.json").write_text(json.dumps(dict(code="abc")))
    (tmp_path / "traces.jsonl").write_text(json.dumps(row))
    db = sqlite3.connect(":memory:")
    db.execute("create table cases(id text primary key,stage,category,payload,cause,version)")
    ingest(db, tmp_path)
    assert db.execute("select stage from cases").fetchone() == ("intent",)
