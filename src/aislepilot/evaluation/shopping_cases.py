"""Deterministic conversation probes. Inject a controlled model plan for each edit."""

import json
import sys
from collections import Counter
from pathlib import Path

from aislepilot.agent.constraints import query_for
from aislepilot.agent.decision import Decision, update_goal
from aislepilot.memory.store import SessionState


def cases():
    products = {
        "耳机": "headphones",
        "话筒": "microphone",
        "吉他": "guitar",
        "洗发水": "shampoo",
        "咖啡机": "coffee maker",
    }
    for label, category in products.items():
        start = "找一款" + label
        for word, key in [("黑色", "black"), ("红色", "red"), ("白色", "white")]:
            for prefix, kind in [
                ("不考虑", "exclude"),
                ("不要", "exclude"),
                ("讨厌", "exclude"),
                ("我不是不喜欢", None),
                ("必须", "require"),
                ("不想买", "exclude"),
                ("优先", "prefer"),
                ("不排除", None),
            ]:
                text = prefix + word
                edits = [dict(kind=kind, value=key, quote=text)] if kind else []
                yield "polarity", [start, text, "换一批"], category, edits, {key: kind}
        for text, lower, upper, cur in [
            ("预算1.5万元", None, 15000, "CNY"),
            ("300到500元之间", 300, 500, "CNY"),
            ("预算两千五块", None, 2500, "CNY"),
            ("价格上限2千元", None, 2000, "CNY"),
            ("预算一万二千元", None, 12000, "CNY"),
            ("预算1,200美元", None, 1200, "USD"),
            ("100至250美元", 100, 250, "USD"),
            ("预算3.2万日元", None, 32000, "JPY"),
            ("预算250元，评分4分以上", None, 250, "CNY"),
            ("预算150欧元", None, 150, "EUR"),
        ]:
            yield "money", [start, text], category, [], dict(low=lower, high=upper, currency=cur)
    for noun, target in [
        ("带话筒的耳机", "headphones"),
        ("给吉他录音的麦克风", "microphone"),
        ("听吉他演奏用的耳机", "headphones"),
        ("带麦克风的耳麦", "headphones"),
        ("吉他弦", "guitar strings"),
        ("麦克风支架", "microphone stand"),
    ]:
        for verb in ["我想买", "帮我挑个", "想换个", "找", "推荐几款"]:
            yield "subject", [verb + noun], target, [], dict(category=target)


def check(row):
    group, turns, query, edits, expected = row
    state = SessionState(session_id="probe")
    for i, text in enumerate(turns):
        goal = update_goal(
            state,
            Decision(
                action="search_products",
                brief="",
                query=query if not i else "",
                changes=edits if i == 1 else [],
            ),
            text,
        )
    actual = {
        "category": goal.category,
        "low": getattr(goal, "min_price", None),
        "high": goal.max_price,
        "currency": goal.currency,
    }
    actual.update({c.value: c.kind for c in goal.conditions})
    return dict(
        group=group,
        turns=turns,
        plan=edits,
        expected=expected,
        actual=actual,
        query=query_for(goal),
        ok=all(actual.get(k) == v for k, v in expected.items()),
    )


if __name__ == "__main__":
    rows = list(map(check, cases()))
    assert len(set(tuple(r["turns"]) for r in rows)) == len(rows)
    Path(sys.argv[1]).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(rows), Counter(r["group"] for r in rows if r["ok"]))
