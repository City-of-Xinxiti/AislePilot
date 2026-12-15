"""Versioned shopping tasks. Controlled state probes and separate live captures."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from aislepilot.agent.decision import Decision, update_goal
from aislepilot.catalog_quality import accessory_title
from aislepilot.evaluation.capture import capture, load
from aislepilot.evaluation.runner import checks as live_checks
from aislepilot.memory.store import SessionState

# Wording families are assigned to one split before any run.
STYLES = [
    ("帮我找", "不考虑", "取消", "换一批", "至少"),
    ("搜一下", "不要", "不要求", "换几款", "不低于"),
    ("推荐几款", "讨厌", "不用考虑", "再换一批", "至少"),
    ("我想看看", "别给我推荐", "撤销", "看看别的", "不低于"),
    ("给我列出", "不想买", "去掉", "再换几款", "至少"),
]
SUBJECTS = [
    ("耳机", "headphones", "通勤", "蓝牙", "bluetooth"),
    ("麦克风", "microphone", "直播", "无线", "wireless"),
    ("吉他", "guitar", "自学弹唱", "黑色", "black"),
    ("咖啡机", "coffee maker", "上班前做咖啡", "白色", "white"),
    ("制冰机", "ice maker", "家庭聚餐", "红色", "red"),
    ("洗面奶", "cleanser", "晚上洁面", "无香", "fragrance free"),
    ("洗发水", "shampoo", "运动后清洁", "无酒精", "alcohol free"),
    ("护发素", "conditioner", "护理染发", "无香", "fragrance free"),
    ("香水", "perfume", "日常上班", "无酒精", "alcohol free"),
    ("化妆刷", "makeup brush", "旅行化妆", "黑色", "black"),
]


def tasks():
    for style, (verb, no, remove, more, threshold) in enumerate(STYLES):
        split = ("dev", "dev", "dev", "validation", "holdout")[style]
        for i, (cn, key, use, attr, english) in enumerate(SUBJECTS):
            start = verb + cn
            amount = 75 + 11 * i + style

            def turn(text, kind=None, key=key, english=english, **extra):
                return dict(
                    text=text,
                    actions=["search_products", "clarify"],
                    subject=key,
                    **({"condition": [english, kind]} if kind else {}),
                    **extra,
                )

            initial = turn(start)
            negative = turn(start + "，" + no + attr, "exclude")
            budget = turn(f"{start}，预算{amount}美元", price=amount, currency="USD")
            rating = turn(f"评分{threshold}4分", rating=4)
            more_turn = turn(more, fresh=True)
            cases = {
                "negation": [negative],
                "reverse": [negative, turn("我不是不喜欢" + attr, "absent")],
                "range": [
                    turn(
                        f"{start}，预算{amount}到{amount + 100}元",
                        low=amount,
                        price=amount + 100,
                        currency="CNY",
                    )
                ],
                "edit": [
                    negative,
                    turn(
                        f"{remove}{attr}限制，预算改成{amount}美元",
                        "absent",
                        price=amount,
                        currency="USD",
                    ),
                ],
                "use": [turn(f"{start}，平时{use}，最好方便携带", usage=use)],
                "reference": [initial, dict(text="第一款怎么样", actions=["get_product"], index=1)],
                "compare": [
                    initial,
                    more_turn,
                    dict(
                        text="第一批第一款和这批第一款有什么区别",
                        actions=["get_product"],
                        compare=True,
                    ),
                ],
                "retain": [budget, rating, turn(more, price=amount, rating=4, fresh=True)],
                "switch": [
                    initial,
                    dict(
                        text="换个话题，帮我找" + SUBJECTS[(i + 1) % 10][0],
                        actions=["search_products", "clarify"],
                        subject=SUBJECTS[(i + 1) % 10][1],
                        new=True,
                    ),
                ],
                "long": [
                    initial,
                    rating,
                    turn(no + attr, "exclude"),
                    turn(remove + attr + "限制", "absent"),
                    more_turn,
                    turn("再换一批", fresh=True, rating=4),
                ],
            }
            for j, (group, turns) in enumerate(cases.items()):
                yield dict(id=f"quality-{style}-{i}-{j}", group=group, split=split, turns=turns)


def checks(t, g):
    conditions = {c["value"]: c["kind"] for c in g["conditions"]}
    out = {}
    for field, slot in [
        ("subject", "category"),
        ("price", "max_price"),
        ("low", "min_price"),
        ("currency", "currency"),
        ("rating", "min_rating"),
    ]:
        if field in t:
            out[field] = g.get(slot) == t[field]
    if "condition" in t:
        key, kind = t["condition"]
        out["condition"] = conditions.get(key, "absent") == kind
    if "usage" in t:
        out["usage"] = any(c["kind"] == "use" and t["usage"] in c["quote"] for c in g["conditions"])
    return out


def probe(row):
    state = SessionState(session_id="probe")
    failures = []
    for i, t in enumerate(row["turns"]):
        # Deliberately leave the model's edits empty to isolate deterministic handling.
        g = update_goal(
            state, Decision(action=t["actions"][0], query=t.get("subject", ""), brief=""), t["text"]
        )
        failures.extend((i, k) for k, v in checks(t, g.model_dump()).items() if not v)
    return failures


def summarize(folder):
    outcome = Counter()
    errors = Counter()
    coverage = Counter()
    for row in load(folder / "traces.jsonl"):
        previous = []
        batches = []
        good = len(row["turns"]) == len(row["results"])
        for t, r in zip(row["turns"], row["results"], strict=False):
            if "error" in r:
                errors["execution"] += 1
                good = False
                break
            result = live_checks(t, r, previous) | checks(t, r["goal"])
            coverage["turns"] += 1
            if r["reply"]["products"]:
                previous = r["reply"]["products"]
                result["main_product"] = not any(
                    accessory_title(p["title"], r["goal"]["category"]) for p in previous
                )
                coverage["with_products"] += 1
            elif r["goal"].get("budget_mode") == "offer":
                coverage["budget_offer"] += 1
            if row["group"] == "retain":
                result["currency"] = r["goal"].get("currency") == row["turns"][0]["currency"]
                result["price"] = r["goal"].get("max_price") == row["turns"][0]["price"]
            cards = {p["product_id"] for p in r["reply"]["products"]}
            if t.get("fresh"):
                result["availability"] = bool(cards)
                result["fresh"] = not any(cards & set(b) for b in batches)
            if t.get("compare"):
                result["compare"] = len(batches) >= 2 and cards == {batches[0][0], batches[-1][0]}
            if cards and r["goal"]["intent"] == "search_products":
                batches.append([p["product_id"] for p in r["reply"]["products"]])
            for key, ok in result.items():
                if not ok:
                    errors[key] += 1
            good &= all(result.values())
        outcome["passed" if good else "failed"] += 1
    summary = dict(outcome=dict(outcome), errors=dict(errors), coverage=dict(coverage))
    (folder / "quality.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=["live", "probe", "report"], default="probe")
    p.add_argument("--split", choices=["dev", "validation", "holdout"])
    p.add_argument("--sample", action="store_true")
    p.add_argument("--style", type=int, choices=range(len(STYLES)))
    args = p.parse_args()
    rows = [r for r in tasks() if not args.split or r["split"] == args.split]
    if args.style is not None:
        rows = [r for r in rows if r["id"].startswith(f"quality-{args.style}-")]
    if args.sample:
        rows = [r for r in rows if r["id"].split("-")[2] == r["id"].split("-")[3]]
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "probe":
        data = [dict(**r, failures=probe(r)) for r in rows]
        (args.folder / "state.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf8"
        )
        print(len(data), Counter(r["group"] for r in data if r["failures"]))
    else:
        if args.mode == "live":
            asyncio.run(capture(args.folder, rows))
        summarize(args.folder)
