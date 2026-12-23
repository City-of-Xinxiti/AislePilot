"""Shopping behavior, tool limits, persistence and streaming."""

import asyncio
import json
from collections import Counter
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from aislepilot.agent.decision import Decision, update_goal
from aislepilot.agent.planner import NextStep, collect
from aislepilot.config import Settings
from aislepilot.evaluation.tasks import tasks
from aislepilot.main import create_app
from aislepilot.memory.store import SessionState, SessionStore
from aislepilot.schemas.catalog import Product, SearchResponse
from aislepilot.tools.product_search import CatalogTools, search_request
from aislepilot.verification import verify, violations


def decision(**kwargs):
    return Decision.model_validate(
        dict({"action": "search_products", "brief": "", "query": "microphone"}, **kwargs)
    )


def item(title="USB microphone", **kwargs):
    return Product(
        product_id="x", source={"dataset": "sample", "record_id": "1"}, title=title, **kwargs
    )


def test_task_distribution():
    rows = tasks()
    assert len({r["id"] for r in rows}) == 500
    assert Counter(r["split"] for r in rows) == {"dev": 350, "holdout": 150}
    assert sorted(Counter(r["group"] for r in rows).values()) == [10] * 4 + [15] * 4 + [50] * 8


def test_corrections():
    s = SessionState(session_id="1")
    goal = update_goal(
        s,
        decision(changes=[{"kind": "require", "value": "wireless", "quote": "无线"}]),
        "找麦克风，必须蓝牙",
    )
    assert search_request(goal).query == "microphone must bluetooth"
    assert violations(item(), goal)
    assert not violations(item("Bluetooth mic"), goal)
    goal = update_goal(s, decision(), "不要蓝牙")
    assert search_request(goal).query == "microphone exclude bluetooth"
    assert not violations(item("no bluetooth"), goal)
    goal = update_goal(s, decision(), "不要求蓝牙")
    assert not goal.conditions
    assert "蓝牙" not in goal.brief
    assert (
        verify(item("Bluetooth", features=["without bluetooth"]), "bluetooth").status == "conflict"
    )


def test_budget_offer():
    class Rank:
        async def search_products(self, q):
            return SearchResponse(
                catalog_id="a",
                query=q.query,
                items=[] if q.currency else [item(price=10), item(price=101, currency="USD")],
            )

    async def run():
        s = SessionState(session_id="1")
        update_goal(s, decision(max_price=100, currency="USD"), "100美元以内")
        tools = CatalogTools(Rank(), s, Settings(_env_file=None))
        assert await tools.search_products() == []
        assert s.goal.budget_mode == "offer"
        update_goal(s, decision(action="browse_by_use"), "可以")
        assert s.goal.max_price == 100 and s.goal.budget_mode == "by_use"
        assert await CatalogTools(Rank(), s, Settings()).search_products() == [item(price=10)]
        update_goal(s, decision(max_price=70), "改为70美元")
        assert s.goal.budget_mode == "strict"

    asyncio.run(run())


def test_invalid_query_rewrite():
    class Rank:
        async def search_products(self, q):
            if q.query != "microphone":
                req = httpx.Request("GET", "http://rank/search")
                raise httpx.HTTPStatusError(
                    "invalid", request=req, response=httpx.Response(422, request=req)
                )
            return SearchResponse(catalog_id="a", query=q.query, items=[item()])

    class Model:
        async def structured(self, messages, schema):
            assert schema is NextStep
            assert "invalid" in messages[-1].content
            return NextStep(action="rewrite_query", query="microphone")

    s = SessionState(session_id="1")
    plan = decision(query="microphone must unknown")
    update_goal(s, plan, "想挑个录音麦克风")
    tools = CatalogTools(Rank(), s, Settings(max_tool_calls=2))
    assert asyncio.run(collect(Model(), tools, plan)) == [item()]
    assert tools.remaining == 0


def test_isolation_and_rollback(tmp_path):
    path = str(tmp_path / "store.db")

    async def run():
        async with SessionStore(path=path).conversation("s", "a") as s:
            s.goal.query = "guitar"
            s.preferences.append("轻便")
        store = SessionStore(path=path)
        with pytest.raises(TimeoutError):
            async with store.conversation("s", "a") as s:
                s.goal.query = "lost"
                raise TimeoutError
        async with store.conversation("s", "b") as s:
            assert not s.preferences and not s.goal.query
        async with store.conversation("s", "a") as s:
            assert s.goal.query == "guitar" and s.preferences == ["轻便"]

    asyncio.run(run())


def test_stream_and_preferences(tmp_path):
    settings = Settings(_env_file=None, database_path=str(tmp_path / "test.db"))
    headers = {"X-Aisle-Visitor": str(uuid4())}
    with TestClient(create_app(settings)) as client:
        r = client.post("/v1/chat/stream", json={"message": "记住偏好：便携"}, headers=headers)
        assert r.headers["content-type"].startswith("text/event-stream")
        assert "event: done" in r.text and "便携" in r.text
        assert r.headers["x-request-id"] in r.text
    with TestClient(create_app(settings)) as client:
        r = client.post("/v1/chat", json={"message": "查看购物偏好"}, headers=headers)
        assert r.json()["reply"] == "便携"
        client.post("/v1/chat", json={"message": "清空购物偏好"}, headers=headers)
        assert (
            "便携"
            not in client.post("/v1/chat", json={"message": "查看购物偏好"}, headers=headers).text
        )


def test_numeric_edits_keep_other_filters_and_reject_generated_numbers():
    s = SessionState(session_id="1")
    update_goal(s, decision(max_price=50, currency="USD"), "找50美元以内的麦克风")
    goal = update_goal(s, decision(min_rating=3, max_price=4), "评分至少4分")
    assert (goal.min_rating, goal.max_price, goal.currency) == (4, 50, "USD")
    goal = update_goal(s, decision(min_rating=4, max_price=200), "按评分从高到低，改成至少3.5分")
    assert (goal.min_rating, goal.max_price) == (3.5, 50)
    goal = update_goal(s, decision(query="guitar"), "换个话题，帮我搜吉他")
    assert goal.query == "guitar" and goal.min_rating is None and goal.max_price is None


def test_only_explicit_agreement_changes_budget_mode():
    for text, expected in [("可以", "by_use"), ("不可以", "strict"), ("先不看", "strict")]:
        s = SessionState(session_id="1")
        update_goal(s, decision(max_price=50, currency="USD"), "找50美元以内的麦克风")
        s.goal.budget_mode = "offer"
        goal = update_goal(s, decision(action="browse_by_use", clear_budget=True), text)
        assert goal.budget_mode == expected and goal.max_price == 50


def test_citations_require_matching_card_and_field():
    from aislepilot.agent.recommend import Comparison, bind_points
    from aislepilot.events import sink
    from aislepilot.tools.product_search import evidence

    p = item()
    points = Comparison(
        points=[
            dict(index=2, field="title", reason="wrong product"),
            dict(index=1, field="features.99", reason="missing source"),
            dict(index=1, field="title", reason="USB 麦克风"),
        ]
    )
    steps = []
    token = sink.set(lambda name, data: steps.append((name, data)))
    try:
        assert bind_points(points, {1: p}, {1: evidence(p, 1)}) == "USB 麦克风"
    finally:
        sink.reset(token)
    assert len(steps) == 1 and steps[0][1]["excerpt"] == p.title
    assert steps[0][1]["source"]["record_id"] == "1"


def test_stream_timeout_and_disconnect_roll_back():
    from aislepilot.api.routes import stream_events
    from aislepilot.events import emit
    from aislepilot.schemas.chat import ChatRequest

    store = SessionStore()

    class Fake:
        async def reply(self, payload, visitor):
            async with store.conversation("active") as state:
                state.goal.query = "uncommitted"
                emit("status", text="正在搜索商品")
                if payload.message == "timeout":
                    raise TimeoutError()
                await asyncio.Event().wait()

    async def run():
        stream = stream_events(Fake(), ChatRequest(message="wait"), None, "abc")
        assert "event: status" in await anext(stream)
        await stream.aclose()
        assert not store.sessions
        frames = [
            f async for f in stream_events(Fake(), ChatRequest(message="timeout"), None, "abc")
        ]
        assert len(frames) == 2 and "event: error" in frames[-1] and "abc" in frames[-1]
        assert not store.sessions

    asyncio.run(asyncio.wait_for(run(), 2))


def test_replay_requires_identical_parameters(tmp_path):
    from aislepilot.evaluation.snapshot import MissingObservation, Snapshot

    s = SessionState(session_id="1")
    q = search_request(update_goal(s, decision(), "麦克风"))
    response = SearchResponse(catalog_id="a", query=q.query, items=[item()])
    event = dict(
        name="search_products", args=[q.model_dump()], kwargs={}, result=response.model_dump()
    )
    (tmp_path / "traces.jsonl").write_text(
        json.dumps(dict(results=[dict(events=[event])])), encoding="utf8"
    )
    replay = Snapshot(tmp_path)
    assert asyncio.run(replay.search_products(q)) == response
    with pytest.raises(MissingObservation):
        asyncio.run(replay.search_products(q.model_copy(update={"page": 2})))


def test_native_tool_allowlist():
    from aislepilot.agent.planner import recovery_tools
    from aislepilot.schemas.chat import ToolCall

    tools = CatalogTools(None, SessionState(session_id="s"), Settings(_env_file=None))
    tools.status = "invalid"
    registry = recovery_tools(tools)

    def call(name, **args):
        return asyncio.run(registry.execute(ToolCall(call_id="a", name=name, arguments=args)))

    assert call("next_page").is_error
    assert call("rewrite_query", query="guitar", other="x").is_error
    assert call("rewrite_query", query="guitar").content["query"] == "guitar"


def test_review_conflicts_and_reindex(tmp_path):
    from aislepilot.reviews import aggregate, build

    path = tmp_path / "r.db"
    source = tmp_path / "music.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(dict(parent_asin="x", text=t)) for t in ["Great sound.", "Poor sound."]
        ),
        encoding="utf8",
    )
    for _ in range(2):
        build(path, [source])
    aspect = aggregate("x", path)["sound"]
    assert aspect["conflict"] and aspect["positive"] == aspect["negative"] == 1
    assert aspect["samples"] == [["music.jsonl", 1], ["music.jsonl", 2]]
    assert not aggregate("other", path)


def test_training_split_and_terminal_reward():
    from aislepilot.training.environment import Episode, generate

    rows = list(generate())
    train = {t["family"] for t in rows if t["split"] == "train"}
    test = {t["family"] for t in rows if t["split"] == "test"}
    assert not train.intersection(test)
    assert len(rows) == 1000
    for row in rows:
        env = Episode(row)
        for step in row["trajectory"]:
            assert step["observation"] == env.observation()
            assert step["chosen"] != step["rejected"]
            assert env.step(step["chosen"]) == step["reward"]
        assert env.done and step["reward"] == 1
        assert Episode(row).step("recommend") == -1


@pytest.mark.parametrize(
    "query",
    ["guitar under 60 USD", "guitar $60", "guitar at least 4 stars", "guitar 4-star and up"],
)
def test_search_keeps_numeric_filters_out_of_terms(query):
    from aislepilot.agent.constraints import catalog_terms

    s = SessionState(session_id="1")
    first = update_goal(
        s, decision(query=query, max_price=60, currency="USD"), "找60美元以内的吉他"
    )
    assert search_request(first).query == "guitar"
    edited = update_goal(s, decision(query=query, max_price=80, currency="USD"), "预算改为80美元")
    assert (search_request(edited).query, edited.max_price) == ("guitar", 80)
    assert catalog_terms("Shure SM58 USB 3.0 48 kHz") == "Shure SM58 USB 3.0 48 kHz"


def test_context_is_used_for_comparison_and_explicit_exclusion_is_kept():
    s = SessionState(session_id="s")
    update_goal(
        s, decision(changes=[dict(kind="use", value="gaming", quote="打游戏")]), "麦克风用来打游戏"
    )
    goal = update_goal(
        s,
        decision(
            query="microphone for gaming on desktop computer",
            changes=[
                dict(kind="exclude", value="keyboard noise", quote="键盘很响"),
                dict(kind="require", value="desktop computer", quote="台式电脑"),
                dict(kind="exclude", value="bluetooth", quote="蓝牙"),
            ],
        ),
        "台式电脑，键盘很响，不要蓝牙，帮我找几款",
    )
    assert [c.kind for c in goal.conditions] == ["use", "environment", "environment", "exclude"]
    assert search_request(goal).query == "microphone exclude bluetooth"
    assert not violations(item("USB microphone without Bluetooth"), goal)


def test_advice_keeps_design_and_removes_unmeasured_ranking():
    from aislepilot.agent.recommend import remove_unmeasured_claims

    original = "A 的支架能调高度，但它的音质和降噪效果不如B，适合对声音要求不高的场景。"
    assert remove_unmeasured_claims(original) == "A 的支架能调高度。"
    assert remove_unmeasured_claims("它的音质更好。") == ""
    assert (
        remove_unmeasured_claims("心形指向能有效减少键盘杂音。") == "心形指向有助于减少键盘杂音。"
    )


def test_exact_model_code_is_preserved_without_query_label():
    s = SessionState(session_id="s")
    goal = update_goal(s, decision(query="microphone 型号 SM58"), "找麦克风，型号 SM58")
    assert search_request(goal).query == "microphone SM58"
    assert violations(item("SM58S"), goal)
    goal = update_goal(s, decision(query="microphone"), "改成型号 SM57")
    assert search_request(goal).query == "microphone SM57"
    assert not violations(item("Model SM57"), goal)


def test_keyboard_noise_needs_directional_evidence():
    from aislepilot.agent.recommend import Comparison, bind_points
    from aislepilot.tools.product_search import evidence

    p = item("Triple capsule mic", features=["Cardioid polar pattern"])
    source = evidence(p, 1, detail=True, query="cardioid")
    point = Comparison(points=[dict(index=1, field="title", reason="三胶囊能减少键盘杂音。")])
    assert not bind_points(point, {1: p}, {1: source}, mic_noise=True)
    point.points[0].field = "features.0.0.0"
    point.points[0].reason = "心形指向的背面朝向键盘，有助于减少杂音。"
    assert bind_points(point, {1: p}, {1: source}, mic_noise=True)


def test_environment_termination_and_truncation():
    from aislepilot.training.environment import ShoppingEnv, generate

    task = next(generate())
    env = ShoppingEnv([task])
    first = env.reset(task["id"], seed=1)
    _, reward, terminated, truncated, _ = env.step("recommend")
    assert reward == -1 and terminated and not truncated
    assert first == env.reset(task["id"], seed=1)
    for _ in range(7):
        _, reward, terminated, truncated, info = env.step("clarify")
        assert sum(info["reward"].values()) == reward
    assert truncated and not terminated
    env.reset(task["id"], seed=1)
    for t in task["trajectory"]:
        _, reward, terminated, truncated, info = env.step(t["chosen"])
    assert terminated and not truncated and info["success"]


@pytest.mark.parametrize(
    "text,query,value",
    [
        ("帮我找几款耳机", "headphones", "earphones"),
        ("帮我找几款洗面奶", "cleanser", "face wash"),
        ("Show me guitar options", "guitar", "learning and playing"),
    ],
)
def test_bare_category_does_not_invent_conditions(text, query, value):
    s = SessionState(session_id="1")
    goal = update_goal(
        s, decision(query=query, changes=[dict(kind="require", value=value, quote=text)]), text
    )
    assert not goal.conditions
    assert search_request(goal).query == query


def test_english_and_chinese_attribute_keys_share_the_same_slot():
    state = SessionState(session_id="s")
    goal = update_goal(
        state,
        decision(
            changes=[
                dict(kind="require", value="蓝牙", quote="必须蓝牙"),
            ]
        ),
        "麦克风必须蓝牙",
    )
    assert [c.value for c in goal.conditions] == ["bluetooth"]
    goal = update_goal(
        state,
        decision(
            changes=[
                dict(kind="exclude", value="Bluetooth", quote="不要蓝牙"),
            ]
        ),
        "不要蓝牙",
    )
    assert [c.kind for c in goal.conditions] == ["exclude"]
    assert goal.brief == "不要蓝牙"


@pytest.mark.parametrize("more", [True, False])
def test_pagination_stops_at_last_page_and_reuses_strategy(more):
    observed = []

    class Rank:
        async def search_products(self, request):
            observed.append((request.page, request.page_strategy))
            return SearchResponse(
                catalog_id="a",
                query=request.query,
                items=[],
                page=request.page,
                page_strategy="a.v1",
                has_more=more and request.page == 1,
            )

    class Model:
        async def structured(self, messages, schema):
            return NextStep(action="next_page")

    s = SessionState(session_id="s")
    plan = decision()
    update_goal(s, plan, "找麦克风")
    tools = CatalogTools(Rank(), s, Settings(_env_file=None))
    assert not asyncio.run(collect(Model(), tools, plan))
    assert observed == ([(1, None), (2, "a.v1")] if more else [(1, None)])


def test_new_shopper_gets_guidance_before_browsing():
    from aislepilot.agent.loop import AgentLoop
    from aislepilot.schemas.chat import ChatRequest, ModelTurn

    class Model:
        async def structured(self, messages, schema):
            return decision(query="makeup brushes")

        async def generate(self, messages, tools):
            return ModelTurn(content="建议先挑常用刷型，练习更方便。你常画哪种妆？预算多少？")

    state = SessionState(session_id="a")
    response = asyncio.run(
        AgentLoop(Model(), None, Settings(_env_file=None)).run(
            ChatRequest(message="化妆新手想买一套刷子"), state
        )
    )
    assert response.reply == "建议先挑常用刷型，练习更方便。你常画哪种妆？"
    assert state.goal.missing_information == "你常画哪种妆？"
    assert not response.products
