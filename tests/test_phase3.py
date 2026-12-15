import asyncio
import json
import sqlite3
from collections import Counter
from types import SimpleNamespace

from aislepilot.agent.claims import claim_sources, weight_comparison
from aislepilot.agent.constraints import category, query_for
from aislepilot.agent.decision import Decision, update_goal
from aislepilot.agent.loop import empty_reply
from aislepilot.agent.planner import collect
from aislepilot.agent.ranking import reorder
from aislepilot.catalog_quality import eligible
from aislepilot.config import Settings
from aislepilot.evaluation.phase3 import probe, tasks
from aislepilot.evaluation.visual_index import calibrate
from aislepilot.memory.store import Constraint, SessionState, ShoppingGoal
from aislepilot.schemas.catalog import Product
from aislepilot.tools.product_search import CatalogTools
from aislepilot.training.quality import export


def item(i, title, *features):
    return Product(
        product_id=str(i),
        title=title,
        features=list(features),
        source=dict(dataset="test", record_id=str(i)),
    )


def change(state, text, **kwargs):
    plan = Decision(
        action="search_products", query=state.goal.query or "headphones", brief="", **kwargs
    )
    return update_goal(state, plan, text)


def test_correction_overrides_model_and_preserves_other_clauses():
    state = SessionState(session_id="changes")
    goal = change(
        state,
        "帮我找耳机，不喜欢蓝牙和无线，必须防水，预算300元",
        changes=[Constraint(kind="prefer", value="bluetooth", quote="不喜欢蓝牙")],
    )
    assert {c.value: c.kind for c in goal.conditions} == {
        "bluetooth": "exclude",
        "wireless": "exclude",
        "waterproof": "require",
    }
    change(state, "取消蓝牙和无线限制，评分至少4分")
    goal = change(state, "最好支持ANC")
    assert [(c.value, c.kind) for c in goal.conditions] == [
        ("waterproof", "require"),
        ("noise cancelling", "prefer"),
    ]
    assert (goal.max_price, goal.currency, goal.min_rating) == (300, "CNY", 4)
    assert "bluetooth" not in query_for(goal)
    assert len(state.edits[1]["replaced"]) == 2


def test_conflict_and_explicit_resolution():
    state = SessionState(session_id="conflict")
    assert change(state, "必须蓝牙，但不要蓝牙").conflicts == ["bluetooth"]
    assert not state.goal.conditions
    goal = change(state, "必须蓝牙")
    assert not goal.conflicts and goal.conditions[0].kind == "require"
    goal = change(state, "必须蓝牙，还是不要蓝牙")
    assert not goal.conflicts and goal.conditions[0].kind == "exclude"
    assert not change(state, "我不是不喜欢蓝牙").conditions


def test_primary_and_occasional_use():
    state = SessionState(session_id="use")
    goals = change(state, "平时打游戏，偶尔录歌")
    assert [(c.value, c.priority) for c in goals.conditions] == [("打游戏", 1), ("录歌", 2)]


def test_accessories_and_sets_are_distinct():
    for goal, title in [
        ("makeup brush", "Makeup Brush Cleaning Mat"),
        ("makeup brush", "Makeup Brush Tree Holder Organizer"),
        ("shampoo", "Shampoo Brush | Hair Scalp Massager"),
        ("coffee maker", "Coffee Maker Carry Bag With a Cover"),
        ("ice maker", "Replacement Filters for Ice Maker"),
        ("microphone", "Microphone Boom Arm"),
        ("guitar", "Guitar Strap"),
    ]:
        assert not eligible(item(1, title), goal)
    assert eligible(item(1, "Makeup Brush Set, 11 Brushes & 1 Brush Cleaner"), "makeup brush")
    assert eligible(item(1, "USB microphone With Microphone Stand"), "microphone")
    assert eligible(item(1, "Makeup Brush Cleaning Mat"), category("帮我找化妆刷清洗垫"))
    assert category("想买个咖啡机收纳包") == "coffee maker carrying case"


def test_budget_offer_keeps_filters_until_user_agrees():
    state = SessionState(session_id="budget")
    state.goal = ShoppingGoal(
        query="headphones",
        category="headphones",
        budget_mode="offer",
        max_price=150,
        currency="USD",
    )
    tools = SimpleNamespace(state=state, status="currency_missing")
    state.pending_question = empty_reply(tools)
    assert "没标币种" in state.pending_question
    change(state, "评分至少4分")
    reply = empty_reply(tools)
    assert "150 USD" in reply and "至少 4 分" in reply and reply.count("？") == 1
    assert change(state, "换一批").budget_mode == "offer"
    goal = change(state, "可以")
    assert (goal.budget_mode, goal.max_price, goal.min_rating) == ("by_use", 150, 4)


def test_claims_require_one_item_and_one_fragment_per_clause():
    fields = {"title": "Wired headphones", "features.0": "USB-C plug", "features.1": "Weight 15 g"}
    assert claim_sources("有线，USB-C接口，重15克", fields, "title") == {
        "title": ["有线"],
        "features.0": ["USB-C接口"],
        "features.1": ["重15克"],
    }
    assert not claim_sources("支持蓝牙", {"title": "No Bluetooth"}, "title")
    assert not claim_sources("有线，重15公斤", fields, "title")
    assert not claim_sources("有线", fields, "other")
    assert not claim_sources("重15克", {"title": "15", "features.0": "grams"}, "title")
    assert not claim_sources("USB-C接口", {"title": "USB-A port"}, "title")


def test_weight_units_and_ambiguous_shipping_data():
    a = item(1, "A", "Weight: 0.1 kg")
    b = item(2, "B", "Weighs 1 oz")
    assert weight_comparison([a, b]) == "B 重 28.35 克，A 重 100 克。"
    c = item(3, "C", "Shipping weight: 10 g")
    assert "缺少" in weight_comparison([a, c])


def test_relevance_is_stable_and_respects_user_sort():
    goal = ShoppingGoal(conditions=[Constraint(kind="use", value="gaming", quote="打游戏")])
    a, b, c = item(1, "Earbuds"), item(2, "Gaming headset"), item(3, "Headphones")
    assert reorder([a, b, c], goal, lambda _: 0, "lexical") == [b, a, c]
    goal.sort = "price_asc"
    assert reorder([a, b, c], goal, lambda _: 0, "lexical") == [a, b, c]


def test_category_recovery_preserves_hard_conditions():
    state = SessionState(session_id="retry")
    state.goal = ShoppingGoal(
        query="portable microphone",
        category="microphone",
        conditions=[
            Constraint(kind="prefer", value="portable", quote="最好便携"),
            Constraint(kind="exclude", value="black", quote="不要黑色"),
        ],
    )
    tools = SimpleNamespace(state=state, remaining=3, has_more=False, status="category")
    seen = []

    async def search(**params):
        tools.remaining -= 1
        seen.append(query_for(state.goal, params["query"]))
        return [] if len(seen) == 1 else ["found"]

    tools.search_products = search
    assert asyncio.run(
        collect(None, tools, Decision(action="search_products", brief="", query=state.goal.query))
    ) == ["found"]
    assert seen == ["portable microphone exclude black", "microphone exclude black"]


def test_detail_keeps_source_identity():
    p = item(1, "Headphones")
    state = SessionState(session_id="detail", products=[p])

    class Rank:
        async def get_product(self, *args, **kwargs):
            return SimpleNamespace(catalog_id="one", item=item(2, "Headphones"))

    tools = CatalogTools(Rank(), state, Settings(_env_file=None))
    assert asyncio.run(tools.get_products([1])) == {}
    assert not tools.observations


def test_calibration_requires_independent_support():
    with sqlite3.connect(":memory:") as db:
        db.execute("create table audit(url,title,version,label,margin,similarity)")
        db.execute("create table decisions(url,title,category,decision,version)")
        labels = []
        for i in range(50):
            db.execute("insert into audit values(?, 'Headphones','v','guitar',4,1)", (str(i),))
            labels.append(
                dict(
                    url=str(i),
                    category="headphones",
                    conflict=True,
                    split="validation" if i % 2 else "calibration",
                )
            )
        assert calibrate(db, labels[:-1]) == [("review", 50)]
        assert calibrate(db, labels) == [("exclude", 50)]
        labels[1]["conflict"] = False
        assert calibrate(db, labels) == [("review", 50)]


def test_task_partitions_and_training_isolation(tmp_path):
    rows = list(tasks())
    assert Counter(r["split"] for r in rows) == {"dev": 300, "validation": 100, "holdout": 100}
    assert len({r["id"] for r in rows}) == 500
    assert not [r["id"] for r in rows if probe(r)]
    sample = [dict(r, failures=[[0, "condition"]]) for r in rows if r["group"] == "negation"]
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(sample), encoding="utf8")
    export(baseline, tmp_path)
    for label, split in [("train", "dev"), ("test", "validation")]:
        items = [
            json.loads(line)
            for line in (tmp_path / f"{label}.jsonl").read_text(encoding="utf8").splitlines()
        ]
        source_ids = {r["id"] for r in sample}
        assert {r["id"] for r in items if r["id"] in source_ids} == {
            r["id"] for r in sample if r["split"] == split
        }
