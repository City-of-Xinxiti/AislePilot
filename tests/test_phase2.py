import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from aislepilot.agent.decision import update_goal
from aislepilot.agent.routing import direct
from aislepilot.config import Settings
from aislepilot.evaluation import runner
from aislepilot.main import create_app
from aislepilot.memory.store import SessionState
from aislepilot.schemas.chat import ChatResponse


def client(tmp_path):
    return TestClient(
        create_app(
            Settings(_env_file=None, environment="local", database_path=str(tmp_path / "test.db"))
        )
    )


def visitor():
    return {"X-Aisle-Visitor": str(uuid4())}


def test_owner_scoped_preferences(tmp_path, monkeypatch):
    a, b = visitor(), visitor()
    url = "/v1/preferences"
    with client(tmp_path) as c:
        assert c.get(url).status_code == 422
        entry = c.patch(url, headers=a, json={"text": "安静", "ttl_days": 1}).json()["items"][0]
        assert entry["source"] == "user"
        assert c.get(url, headers=b).json()["items"] == []
        change = {"id": entry["id"], "text": "轻便"}
        assert c.patch(url, headers=b, json=change).status_code == 404
        assert (
            c.patch(url, headers=a, json=change).json()["items"][0]["expires_at"]
            == entry["expires_at"]
        )
        c.delete(url + "/" + entry["id"], headers=b)
    with client(tmp_path) as c:
        assert (
            c.post("/v1/chat", headers=a, json={"message": "查看购物偏好"}).json()["reply"]
            == "轻便"
        )
        with monkeypatch.context() as m:
            m.setattr(time, "time", lambda: entry["expires_at"] + 1)
            assert c.get(url, headers=a).json()["items"] == []
        c.post("/v1/chat", headers=a, json={"message": "记住偏好：低噪音"})
        item = c.get(url, headers=a).json()["items"][0]
        assert item["source"] == "chat"
        assert c.delete(url + "/" + item["id"], headers=a).json()["items"] == []


def test_preference_retry_after_clear(tmp_path):
    owner = visitor()
    first = {**owner, "Idempotency-Key": "remember"}
    message = {"message": "记住偏好：轻便"}
    with client(tmp_path) as c:
        sid = c.post("/v1/chat", headers=first, json=message).json()["session_id"]
        c.post(
            "/v1/chat",
            headers={**owner, "Idempotency-Key": "clear"},
            json={"message": "清空购物偏好", "session_id": sid},
        )
    with client(tmp_path) as c:
        assert c.post("/v1/chat", headers=first, json=message).json()["session_id"] == sid
        assert c.get("/v1/preferences", headers=owner).json()["items"] == []
        assert (
            c.post("/v1/chat", headers=first, json={"message": "记住偏好：安静"}).status_code == 409
        )


def test_replay_and_delete(tmp_path):
    a, b = visitor(), visitor()
    a["Idempotency-Key"] = "request"
    body = {"message": "找耳机"}
    calls = []

    async def run(request, state):
        calls.append(request.message)
        return ChatResponse(session_id=state.session_id, reply=f"结果{len(calls)}")

    with client(tmp_path) as c:
        c.app.state.service.agent.run = run
        sid = c.post("/v1/chat", headers=a, json=body).json()["session_id"]
    with client(tmp_path) as c:
        c.app.state.service.agent.run = run
        url = "/v1/sessions/" + sid
        c.delete(url, headers=b)
        replay = c.post("/v1/chat/stream", headers=a, json=body)
        assert "结果1" in replay.text and "event: done" in replay.text
        assert c.post("/v1/chat", headers=a, json={"message": "找吉他"}).status_code == 409
        assert len(calls) == 1
        assert c.delete(url, headers=a).status_code == 200
        assert c.post("/v1/chat", headers=a, json=body).json()["reply"] == "结果2"


def test_budget_and_edits():
    state = SessionState(session_id="test")
    for text in ("帮我找耳机，预算200美元", "评分改成4.5分", "预算改为150"):
        plan = direct(text, state)
        assert plan
        goal = update_goal(state, plan, text)
    assert (goal.max_price, goal.currency, goal.min_rating) == (150, "USD", 4.5)
    assert direct("预算改成300元，换成有线的", state) is None
    assert direct("找麦克风", state).new_topic


def test_blind_manifest():
    data = Path(runner.__file__).with_name("blind.jsonl").read_text(encoding="utf8")
    assert (
        hashlib.sha256(data.encode()).hexdigest()
        == "0679eafb8bcbd22bffab98195cad3c098cf7e68df1ee0f04eb2706d4029c620d"
    )
    rows = list(map(json.loads, data.splitlines()))
    assert len({r["id"] for r in rows}) == len(rows) == 50
    assert all(r["split"] == "blind" for r in rows)


def test_checkpoint_retries_after_timeout(tmp_path):
    from aislepilot.agent.decision import Decision
    from aislepilot.schemas.chat import ModelTurn

    a = visitor()
    a["Idempotency-Key"] = "resume"
    counts = []

    async def plan(messages, schema):
        counts.append(schema.__name__)
        return Decision(action="advise", query="", brief="使用场景")

    async def generate(messages, tools):
        if len(counts) == 1:
            counts.append("timeout")
            raise TimeoutError()
        return ModelTurn(content="可以先看使用环境。")

    for code in (504, 200):
        with client(tmp_path) as c:
            model = c.app.state.service.agent.model
            model.structured = plan
            model.generate = generate
            response = c.post("/v1/chat", headers=a, json={"message": "怎么理解拾音范围"})
            assert response.status_code == code
    assert counts == ["Decision", "timeout"]


def test_first_question_keeps_priority():
    from aislepilot.agent.routing import first_question

    state = SessionState(session_id="test")
    text = "想买个麦克风，平时打游戏，偶尔录歌"
    plan = first_question(text, state)
    assert plan.action == "clarify"
    goal = update_goal(state, plan, text)
    assert [(c.quote, c.priority) for c in goal.conditions] == [("平时打游戏", 1), ("偶尔录歌", 2)]
    assert first_question(text, state) is None
    assert first_question("想买个麦克风，必须是无线的", SessionState(session_id="fresh")) is None


def test_mcp_scope_and_query_schema():
    import asyncio

    from aislepilot.tools.mcp import dispatch, registry

    tools = registry(None)

    def request(method, **params):
        return asyncio.run(
            dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, tools)
        )

    names = {v["name"] for v in request("tools/list")["result"]["tools"]}
    assert names == {"search_products", "get_product", "compare_products"}
    assert request("tools/call", name="preferences")["error"]["code"] == -32602
    assert request(
        "tools/call", name="search_products", arguments={"query": "headphones", "max_price": 100}
    )["result"]["isError"]


def test_seeded_preferences(tmp_path):
    from aislepilot.training.environment import dataset

    info = dataset(tmp_path, per_family=4, pairs=20)
    assert (info["training_tasks"], info["test_tasks"]) == (32, 8)

    def ids(file):
        return {
            json.loads(line)["id"]
            for line in (tmp_path / file).read_text(encoding="utf8").splitlines()
        }

    assert ids("preferences.jsonl") <= ids("train.jsonl")
    assert not ids("train.jsonl") & ids("test.jsonl")
    assert info == dataset(tmp_path, per_family=4, pairs=20)


def test_versions_refresh_cached_passages(tmp_path, monkeypatch):
    import pytest

    np = pytest.importorskip("numpy")
    from aislepilot import retrieval
    from aislepilot.verification import Evidence

    file = tmp_path / "tokenizer.json"
    file.touch()
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx/model_quantized.onnx").touch()
    path = str(tmp_path)
    records = tuple(
        Evidence("x", "test", "a", str(i), "term" if i < 20 else "best") for i in range(21)
    )
    calls = []

    def infer(path, texts):
        calls.append(len(texts))
        return np.asarray([[float(text != "term")] for text in texts])

    monkeypatch.setattr(retrieval, "infer", infer)

    def query(text):
        return retrieval.rank_chunks(
            records, text, 1, path, None, retrieval.model_version(path), None
        )[0]

    assert query("use").text == query("case").text == "best"
    assert calls.count(21) == 1
    import os

    os.utime(file, (1000, 1000))
    assert query("use").text == "best"
    assert calls.count(21) == 2


def test_quoted_money_does_not_consume_ratings():
    from aislepilot.agent.decision import Decision

    for text, amount, currency in [
        ("找耳机，预算两百五块", 250, "CNY"),
        ("预算一千零五十美元，至少4分", 1050, "USD"),
        ("预算150USD", 150, "USD"),
    ]:
        state = SessionState(session_id="test")
        goal = update_goal(
            state,
            Decision(action="search_products", brief="耳机", query="headphones", currency="USD"),
            text,
        )
        assert (goal.max_price, goal.currency) == (amount, currency)
    state = SessionState(session_id="test")
    goal = update_goal(
        state,
        Decision(action="search_products", brief="支架", query="guitar stand"),
        "支架高度不超过2米",
    )
    assert goal.max_price is None


def test_replay_requires_evidence_and_currency():
    from aislepilot.training.replay import Case, Replay

    case = Case("dev", "catalog", ("x",), (), True, ("x",))
    env = Replay(case)
    for action in ["search_products", "get_product", "verify_constraints"]:
        assert env.step(action)[1] == -0.04
    assert env.step("offer_by_use")[1] == 1
    assert Replay(case).step("recommend")[1] == -1


def test_human_calibration_is_separate(tmp_path):
    from aislepilot.evaluation.judge import calibration

    row = dict(id="dev", turn=1, run=0, factual=True, useful=False, repeated=False)
    (tmp_path / "judge.jsonl").write_text(json.dumps(row), encoding="utf8")
    assert calibration(tmp_path)["useful"]["agreement"] is None
    (tmp_path / "reviews.jsonl").write_text(json.dumps({**row, "useful": True}), encoding="utf8")
    assert calibration(tmp_path)["useful"]["agreement"] == 0
    assert calibration(tmp_path)["factual"]["agreement"] == 1


def test_search_uses_grounded_features_and_verifies_numeric_citations():
    from aislepilot.agent.constraints import query_for
    from aislepilot.agent.decision import Decision
    from aislepilot.agent.recommend import Selection, bind_points
    from aislepilot.evaluation.runner import valid_citations
    from aislepilot.events import sink
    from aislepilot.schemas.catalog import Product
    from aislepilot.tools.product_search import evidence

    state = SessionState(session_id="a")
    goal = update_goal(
        state, Decision(action="search_products", brief="", query="shampoo"), "找洗发水，必须无香"
    )
    assert query_for(goal) == "shampoo fragrance free"
    p = Product(
        product_id="x",
        title="Shampoo",
        source=dict(dataset="x", record_id="1"),
        average_rating=4.5,
        rating_number=3,
    )
    cards = [p.model_dump(mode="json")]
    points = Selection(points=[dict(index=1, field="average_rating", reason="品质有保障")])
    steps = []
    token = sink.set(lambda name, data: steps.append({"name": name, **data}))
    try:
        result = bind_points(points, {1: p}, {1: evidence(p, 1)})
    finally:
        sink.reset(token)
    assert "品质" not in result and "较少" in result
    assert valid_citations(cards, steps)
    steps[0]["excerpt"] = "4"
    assert not valid_citations(cards, steps)


def test_rollout_uses_generated_actions():
    from aislepilot.training.environment import generate
    from aislepilot.training.rollout import evaluate

    rows = list(generate(per_family=2))
    assert evaluate(rows, lambda obs: ["bad"] * len(obs))["valid"] == 0

    def expert(obs):
        for state in obs:
            items = state["candidates"]
            if not state["currency"]:
                yield "clarify"
            elif items is None:
                yield "search_products"
            elif not items:
                yield "empty"
            elif "compatible" not in items[0]:
                yield "get_product"
            elif not state["verified"]:
                yield "verify_constraints"
            else:
                yield "recommend"

    assert evaluate(rows, expert)["completed"] == len(rows)


def test_grounded_guidance_uses_only_open_questions():
    from aislepilot.agent.routing import guided_choice

    state = SessionState(session_id="a", turn=1)
    state.goal.category = "guitar"
    key, text = guided_choice(state, "想学吉他，练琴怕吵到别人")
    assert key == "instrument" and "仍会有拨弦声" in text and text.count("？") == 1
    assert guided_choice(state, "我用的是古典吉他，想安静练习") is None
    state.goal.category = "guitar strings"
    key, text = guided_choice(state, "第一次自己换吉他弦")
    assert key == "instrument" and "镀膜" not in text
    assert guided_choice(state, "古典吉他弦怎么装") is None
    state.turn = 2
    assert guided_choice(state, "第一次自己换吉他弦") is None
