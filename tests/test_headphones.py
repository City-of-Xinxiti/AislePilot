import asyncio
import json

import pytest

from aislepilot.agent.constraints import query_for
from aislepilot.agent.decision import Decision, update_goal
from aislepilot.agent.headphones import fit, normalize_fit
from aislepilot.config import Settings
from aislepilot.memory.store import Constraint, SessionState
from aislepilot.schemas.catalog import Product, SearchResponse
from aislepilot.tools.product_search import CatalogTools
from aislepilot.verification import verify, violations


def headphones():
    state = SessionState(session_id="audio")
    update_goal(state, Decision(action="clarify", brief="", query="headphones"), "帮我选副耳机")
    return state


def item(number, title):
    return Product(
        product_id=str(number),
        title=title,
        source={"dataset": "meta_Musical_Instruments.jsonl", "record_id": str(number)},
    )


@pytest.mark.parametrize(
    "reject",
    [
        "不喜欢头戴式",
        "不太喜欢头戴的",
        "不接受头戴式",
        "头戴式的我不喜欢",
        "不要戴头上的",
        "avoid over-ear",
    ],
)
def test_negative_fit_survives_followups_and_can_be_removed(reject):
    state = headphones()
    plan = Decision(
        action="search_products",
        query="over-ear headphones",
        brief="",
        changes=[
            dict(kind="prefer", quote=reject, value="over-ear"),
            dict(kind="prefer", quote="轻巧", value="lightweight"),
            dict(kind="use", quote="上班路上", value="commute"),
        ],
    )
    goal = update_goal(state, plan, "上班路上用，" + reject + "，轻巧些")
    assert fit(goal) == "exclude"
    assert query_for(goal) == "headphones earbuds"
    assert {c.value for c in goal.conditions} == {"over-ear", "commute", "lightweight"}
    goal = update_goal(state, Decision(action="search_products", query="", brief=""), "换几款")
    assert fit(goal) == "exclude"
    goal = update_goal(
        state, Decision(action="search_products", query="headphones", brief=""), "头戴式也可以"
    )
    assert fit(goal) is None and query_for(goal) == "headphones"
    assert {c.value for c in goal.conditions} == {"commute", "lightweight"}


def test_old_negative_preference_is_repaired():
    conditions = {
        "over-ear": Constraint(kind="prefer", quote="不喜欢头戴的", value="over-ear", turn=2)
    }
    normalize_fit(conditions, "", 3)
    assert conditions["over-ear"].kind == "exclude"
    assert conditions["over-ear"].turn == 2


def test_mixed_catalog_filters_form_category_and_duplicates(tmp_path, monkeypatch):
    monkeypatch.setenv("PILOT_METADATA_DIR", str(tmp_path))
    titles = [
        "Studio Over Ear Headphones",
        "Headphones",
        "Headphones with mic",
        "Wired Earbuds",
        "Wired Earbuds",
        "Mini In-Ear Headphones",
        "Mini In-Ear Headphones, 40mm driver",
        "Earbuds Case for Sport",
        "On-Ear Headphones",
    ]
    categories = [
        "Headphones",
        "Headphones",
        "Headphones",
        "Acoustic Violins",
        "Acoustic Guitars",
        "Earphones",
        "Earphones",
        "Earphones",
        "Headphones",
    ]
    products = [item(i, t) for i, t in enumerate(titles, 1)]
    products[2].features = ["Over-ear padded cups and in-ear accessories"]
    (tmp_path / products[0].source.dataset).write_text(
        "".join(
            json.dumps(dict(parent_asin=p.product_id, title=p.title, categories=[c])) + "\n"
            for p, c in zip(products, categories, strict=True)
        ),
        encoding="utf8",
    )
    state = headphones()
    goal = update_goal(
        state, Decision(action="search_products", query="headphones", brief=""), "别推荐头戴式"
    )
    assert [verify(p, "over-ear").status for p in products[:4]] == [
        "supported",
        "unknown",
        "conflict",
        "unsupported",
    ]
    assert violations(products[-1], goal)

    class Rank:
        async def search_products(self, q):
            assert "earbuds" in q.query
            return SearchResponse(query=q.query, catalog_id="audio", items=products)

    tools = CatalogTools(Rank(), state, Settings(_env_file=None))
    assert asyncio.run(tools.search_products()) == [products[5]]
