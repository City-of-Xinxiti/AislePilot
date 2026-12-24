import asyncio

import pytest

from aislepilot.agent.claims import grounded, weight_comparison
from aislepilot.agent.decision import Decision, update_goal
from aislepilot.agent.history import remember, resolve
from aislepilot.agent.routing import direct
from aislepilot.catalog_quality import eligible
from aislepilot.config import Settings
from aislepilot.evaluation.shopping_cases import cases, check
from aislepilot.memory.store import SessionState
from aislepilot.schemas.catalog import Product, SearchResponse
from aislepilot.tools.product_search import CatalogTools, matches, search_request
from aislepilot.verification import verify, violations


def change(state, text, query="", **kw):
    return update_goal(state, Decision(action="search_products", brief="", query=query, **kw), text)


def product(i, title, **kw):
    return Product(
        product_id=str(i), title=title, source=dict(dataset="test", record_id=str(i)), **kw
    )


def test_conversation_probes():
    data = list(cases())
    assert len({tuple(c[1]) for c in data}) == 200
    assert not [result for case in data if not (result := check(case))["ok"]]


@pytest.mark.parametrize("quote", ["头戴式我戴不了", "不喜欢头戴式", "别给我推荐头戴式"])
def test_exclusion_overrides_bad_model(quote):
    state = SessionState(session_id="case")
    g = change(
        state,
        "耳机，" + quote,
        "headphones",
        changes=[dict(value="over-ear", kind="prefer", quote=quote)],
    )
    assert violations(product(1, "Over-ear headphones"), g)
    assert not violations(product(2, "Wireless earbuds"), g)
    g = change(state, "也不要入耳式")
    assert "earbuds" not in search_request(g).query
    assert violations(product(2, "Wireless earbuds"), g)


@pytest.mark.parametrize(
    "unit,code",
    [
        ("英镑", "GBP"),
        ("港币", "HKD"),
        ("GBP", "GBP"),
        ("hkd", "HKD"),
        ("日元", "JPY"),
        ("美元", "USD"),
        ("欧元", "EUR"),
        ("人民币", "CNY"),
        ("RMB", "CNY"),
    ],
)
def test_budget_range_fast_path(unit, code):
    state = SessionState(session_id="range")
    text = f"找耳机，预算100到200{unit}"
    goal = update_goal(state, direct(text, state), text)
    assert (goal.min_price, goal.max_price, goal.currency) == (100, 200, code)
    request = search_request(goal)
    assert not matches(product(1, "Headphones", price=99, currency=code), request, goal)
    assert matches(product(2, "Headphones", price=100, currency=code), request, goal)


def test_prices():
    s = SessionState(session_id="budget")
    text = "帮我找个麦克风，预算1.5万元"
    g = update_goal(s, direct(text, s), text)
    assert g.max_price == 15000 and g.currency == "CNY"
    g = change(s, "改成300到500元，评分至少4分")
    q = search_request(g)
    for price in [200, 300, 500, 600]:
        assert matches(product(1, "Mic", price=price, currency="CNY", average_rating=5), q, g) == (
            300 <= price <= 500
        )
    assert not change(s, "取消预算", clear_budget=True).min_price


def test_compound_subject_and_conflicting_evidence():
    s = SessionState(session_id="mixed")
    g = change(s, "帮我找带麦克风的耳机", "gaming headset with microphone")
    assert g.category == "headphones"
    assert "microphone" not in search_request(g).query
    assert not eligible(product(2, "USB Gaming Microphone"), g.category)
    assert not violations(product(1, "Headset with Microphone"), g)
    assert violations(product(2, "Wireless Headphones"), g)
    assert (
        verify(product(4, "Wired Earphones with Wireless Charging Case"), "wireless").status
        == "unsupported"
    )
    for item in ["Earbuds Cleaning Kit", "Earbuds Charging Case", "Headphones Travel Bag"]:
        assert not eligible(product(3, item), "headphones")


def test_persisted_history_and_filter():
    items = [product(i, f"Model {i} In-ear headphones") for i in range(7)]
    s = SessionState(session_id="batches")
    change(s, "找一款入耳式耳机", "headphones")
    for batch in [items[:2], items[2:4], items[4:5]]:
        remember(s, batch)
    s.products = items[4:5]
    s = SessionState.model_validate_json(s.model_dump_json())
    results = resolve(s, "上一批第二款和最开始推荐的第一款哪个更轻")
    assert [p.product_id for p in results] == ["3", "0"]
    assert resolve(s, "第十批第一款呢") == []

    class Rank:
        async def search_products(self, q):
            return SearchResponse(
                catalog_id="example", query=q.query, items=items + [product(8, "On-Ear Headphones")]
            )

    tools = CatalogTools(Rank(), s, Settings(_env_file=None))
    assert asyncio.run(tools.search_products(different_products=True)) == items[5:]
    change(s, "改买吉他", "guitar")
    assert not s.batches and not s.products and not s.goal.conditions


@pytest.mark.parametrize(
    "claim",
    ["重4克", "有主动降噪", "续航12小时", "配备USB-C", "采用硅胶", "支持iPhone", "轻便设计"],
)
def test_unsupported_spec(claim):
    assert not grounded(claim, "ACME Wired Earphones")


def test_evidence():
    assert grounded("重4克，配备USB-C", "Weight: 4g with USB-C")
    assert not grounded("重4克", "Weight: 14g")
    assert not grounded("支持蓝牙", "No Bluetooth")
    a = product(1, "First", features=["Weight: 4g"])
    b = product(2, "Second", features=["Shipping weight: 3g"])
    assert "无法判断" in weight_comparison([a, b])
    b.features = ["Weighs 2 grams"]
    assert weight_comparison([a, b]).startswith("Second")


@pytest.mark.parametrize(
    "title",
    [
        "G733 Mic Replacement for Wireless Gaming Headset",
        "Mic Replacement for Gaming Headset with Inline Mute",
        "Headset Ear Pads for Gaming",
        "Spare Parts for Wireless Headphones",
        "Vention Headphone Splitter Cable 3.5mm",
        "Wireless Microphone Headset for Teaching",
    ],
)
def test_headset_parts(title):
    assert not eligible(product(1, title), "headphones")


def test_offline_index(tmp_path, monkeypatch):
    import json

    from aislepilot import catalog_quality

    dataset = "meta_Musical_Instruments.jsonl"
    raw = tmp_path / dataset
    raw.write_text(
        json.dumps(
            dict(categories=["DJ Headphones"], title="In-ear Headphones", parent_asin="test")
        ),
        encoding="utf8",
    )
    index = tmp_path / "index.sqlite3"
    catalog_quality.build(tmp_path, index)
    monkeypatch.setenv("PILOT_METADATA_DIR", str(tmp_path))
    monkeypatch.setattr(catalog_quality, "INDEX", index)
    p = Product(
        product_id="test", title="In-ear Headphones", source=dict(dataset=dataset, record_id="1")
    )
    assert not eligible(p, "headphones")
    assert catalog_quality.lookup(p.model_copy(update={"product_id": "other"})) == (None, None)


def test_weight_claims_and_fallback():
    from aislepilot.agent.claims import supported_alternative

    assert not grounded("重量略高于首选", "Wired Earbuds")
    assert not grounded("虽然音质优秀。", "Wired Earbuds")
    goal = change(SessionState(session_id="check"), "找入耳式耳机，通勤轻便", "headphones")
    p = product(1, "Sports In-Ear Earphones", features=["Lightweight earbuds"])
    source, line = supported_alternative(p, goal)
    assert source.text == "Lightweight earbuds" and "轻量" in line


def test_supplemental_examples():
    from aislepilot.training.corrections import trajectories
    from aislepilot.training.environment import Episode

    rows = list(trajectories())
    assert len(rows) == 48
    for row in rows:
        assert row["split"] == "train"
        env = Episode(row)
        for step in row["trajectory"]:
            assert step["observation"] == env.observation()
            assert env.step(step["chosen"]) == step["reward"]
        assert step["reward"] == 1


def test_commuting_does_not_narrow_earbud_recall():
    s = SessionState(session_id="case")
    change(s, "给我找几款适合通勤的入耳式耳机，轻便一点的", "headphones in-ear commute lightweight")
    q = search_request(s.goal)
    assert q.query == "headphones earbuds"
    assert {c.value for c in s.goal.conditions} == {"commute", "lightweight", "in-ear"}
    g = change(s, "换一批")
    assert search_request(g) == q
    assert violations(product(8, "Wireless On-ear Headphones"), g)


def test_empty_category_with_instrument_specs(tmp_path, monkeypatch):
    import json

    from aislepilot import catalog_quality

    dataset = "meta_Musical_Instruments.jsonl"
    raw = tmp_path / dataset
    raw.write_text(
        json.dumps(
            dict(
                categories=[],
                details={"Number of Keyboard Keys": "61"},
                title="Wired in-Ear Earbuds",
                parent_asin="test",
            )
        ),
        encoding="utf8",
    )
    monkeypatch.setenv("PILOT_METADATA_DIR", str(tmp_path))
    p = Product(
        product_id="test", title="Wired in-Ear Earbuds", source=dict(dataset=dataset, record_id="1")
    )
    assert not eligible(p, "headphones")
    index = tmp_path / "index.sqlite3"
    catalog_quality.build(tmp_path, index)
    monkeypatch.setattr(catalog_quality, "INDEX", index)
    assert not eligible(p, "headphones")


def test_promotional_certainty_and_unsupported_comparisons():
    assert not grounded("减少90%外部噪音", "blocks 90% noise")
    assert not grounded("任何环境都能清晰通话", "microphone")
    assert not grounded("重量和便携性可能不如另一款", "lightweight")
    assert grounded("采用轻量设计", "lightweight")


@pytest.mark.parametrize(
    "value,code", [("89.5 美元", "USD"), ("89.5元", "CNY"), ("89.5EUR", "EUR")]
)
def test_explicit_spending_limit_and_cancel_with_sort(value, code):
    state = SessionState(session_id="limit")
    goal = change(state, f"给我挑几款麦克风，最多 {value}", "microphone")
    assert (goal.max_price, goal.currency) == (89.5, code)
    for text in ("预算取消，按评分排序", "取消预算限制，按评分从高到低"):
        plan = direct(text, state)
        assert plan.action == "search_products"
        goal = update_goal(state, plan, text)
        assert (goal.query, goal.sort) == ("microphone", "rating_desc")
        assert (goal.min_price, goal.max_price, goal.currency) == (None, None, None)


def test_item_count_is_not_a_budget():
    state = SessionState(session_id="count")
    goal = change(state, "找咖啡机，最多 3 款，评分至少4分", "coffee maker")
    assert goal.max_price is None
    assert goal.min_rating == 4


@pytest.mark.parametrize(
    "request_text", ["请推荐几款", "列几款", "我打算购买", "挑一下", "给我搜搜"]
)
def test_search_with_explicit_currency_ceiling(request_text):
    state = SessionState(session_id="ceiling")
    text = f"{request_text}咖啡机，最多 129.5 eur"
    plan = direct(text, state)
    assert plan.action == "search_products"
    goal = update_goal(state, plan, text)
    assert (goal.query, goal.max_price, goal.currency) == ("coffee maker", 129.5, "EUR")
    assert direct("推荐几款咖啡机，最多3款", state) is None
    assert direct("找咖啡机，最多80美元，不要红色", state) is None
