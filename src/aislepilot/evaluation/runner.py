"""Run task suites and rescore recorded answers against independent expectations."""

import argparse
import asyncio
import json
import math
import re
from collections import Counter
from pathlib import Path

from aislepilot.evaluation.capture import capture, load
from aislepilot.evaluation.tasks import tasks


def key(p):
    return p["product_id"], p["source"]["dataset"], p["source"]["record_id"]


def valid_citations(cards, steps):
    from aislepilot.schemas.catalog import Product
    from aislepilot.verification import chunks

    records = {key(c): Product.model_validate(c) for c in cards}
    citations = [step for step in steps if step["name"] == "citation"]
    for citation in citations:
        item = records.get(key(citation))
        if item is None or not citation.get("reason", "").strip():
            return False
        passages = {piece.field: piece.text for piece in chunks(item)}
        passages["title"] = item.title
        for field in ("average_rating", "rating_number"):
            value = getattr(item, field)
            if value is not None:
                passages[field] = str(value)
        excerpt = citation.get("excerpt")
        if (
            citation["field"] in ("average_rating", "rating_number")
            and passages.get(citation["field"]) != excerpt
        ):
            return False
        if not excerpt or not passages.get(citation["field"], "").startswith(excerpt):
            return False
    return bool(citations) and set(records) == {key(c) for c in citations}


def checks(expected, observed, previous):
    if "error" in observed:
        return {"execution": False}
    goal = observed["goal"]
    events = observed["events"]
    reply = observed["reply"]
    cards = reply["products"]
    decision = next(
        (st for st in observed.get("steps", []) if st["name"] == "plan"),
        events[0].get("result", {}) if events else {},
    )
    calls = [
        e for e in events if e["name"] in ("get_product", "search_products", "recommendations")
    ]
    results = {"intent": (goal.get("intent") or decision.get("action")) in expected["actions"]}
    for field, name in [
        ("price", "max_price"),
        ("currency", "currency"),
        ("rating", "min_rating"),
        ("sort", "sort"),
    ]:
        if field in expected:
            results[field] = expected[field] == goal[name]
    if "category" in expected:
        results["category"] = all(
            w.rstrip("s") in re.sub(r"\bmic\b", "microphone", goal["query"].lower())
            for w in expected["category"].split()
        )
    if "removed" in expected:
        results["removed"] = not any(
            c["value"].lower() == expected["removed"] for c in goal.get("conditions", [])
        )
    if expected.get("new"):
        results["topic"] = decision.get("new_topic", False)
    if expected.get("rating") is not None:
        results["rating_separate"] = not re.search(
            r"rating|stars?", goal["query"], re.I
        ) and not any("rating" in c["value"] for c in goal.get("conditions", []))
    if "cards" in expected:
        results["cards"] = bool(cards) == expected["cards"]
    if expected.get("no_tools"):
        results["no_tools"] = not calls
    if expected.get("question"):
        results["clarification"] = len(re.findall("[?？]", reply["reply"])) == 1
    if "index" in expected:
        i = expected["index"] - 1
        results["reference"] = (
            (i < len(previous) and [key(c) for c in cards] == [key(previous[i])])
            if i < len(previous)
            else not cards and not calls
        )
    observed_items = {}
    for event in calls:
        data = event.get("result", {})
        for item in [data["item"]] if "item" in data else data.get("items", []):
            observed_items[key(item)] = item
    if calls:
        results["tool_params"] = not any(c.get("status") == 422 for c in calls)
    if cards:
        if "steps" in observed:
            results["citation"] = valid_citations(cards, observed["steps"])
        results["identity"] = all(observed_items.get(key(c)) == c for c in cards)
        results["rating_limit"] = all(
            goal["min_rating"] is None or (c["average_rating"] or 0) >= goal["min_rating"]
            for c in cards
        )
        if goal["max_price"] is not None:
            results["budget_limit"] = all(
                (goal["budget_mode"] == "by_use" and not c["currency"])
                or (
                    c["currency"] == goal["currency"]
                    and c["price"] is not None
                    and c["price"] <= goal["max_price"]
                )
                for c in cards
            )
    if "attribute" in expected:
        attr = expected["attribute"]
        from aislepilot.schemas.catalog import Product
        from aislepilot.verification import verify

        if cards:
            results["attribute"] = all(
                verify(Product.model_validate(c), attr).status
                == ("unsupported" if expected["exclude"] else "supported")
                for c in cards
            )
        results["constraint_query"] = any(attr in str(e["args"]).lower() for e in calls) or any(
            c["value"] == attr and c["kind"] == ("exclude" if expected["exclude"] else "require")
            for c in goal.get("conditions", [])
        )
    return results


def report(folder):
    meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
    planned = len(meta["tasks"]) * meta["repeat"]
    reviews = {(r["id"], r["run"], r["turn"]): r for r in load(folder / "reviews.jsonl")}
    rows = list(load(folder / "traces.jsonl"))
    latency, failures, manual = [], [], []
    counts, passes, groups, success = Counter(), Counter(), Counter(), Counter()
    catalogs = set()
    costs = Counter()
    outcomes = {}
    usage_turns = 0
    phases = {}
    repeats = 0
    local = 0
    for row in rows:
        previous = []
        passed = len(row["results"]) == len(row["turns"])
        for i, (spec, result) in enumerate(zip(row["turns"], row["results"], strict=False), 1):
            metrics = checks(spec, result, previous)
            latency.append(result["ms"])
            usage_turns += any(step["name"] == "usage" for step in result.get("steps", []))
            for step in result.get("steps", []):
                if step["name"] == "repeated_question":
                    repeats += 1
                if step["name"] == "phase":
                    phases.setdefault(step["stage"], []).append(step["duration"])
                    local += int(step.get("local", False))
                if step["name"] == "usage":
                    costs["input_tokens"] += step["prompt"] or 0
                    costs["output_tokens"] += step["completion"] or 0
            for event in result["events"]:
                costs[event["name"]] += 1
            for e in result["events"]:
                if "catalog_id" in e.get("result", {}):
                    catalogs.add(e["result"]["catalog_id"])
            if "reply" in result:
                review = reviews.get((row["id"], row["run"], i))
                if review and all(
                    type(review.get(f)) is bool for f in ("factual", "useful", "repeated")
                ):
                    for field in ("factual", "useful", "repeated"):
                        if type(review.get(field)) is bool:
                            metrics["no_repeat" if field == "repeated" else field] = (
                                review[field] if field != "repeated" else not review[field]
                            )
                else:
                    manual.append(
                        dict(
                            id=row["id"],
                            run=row["run"],
                            turn=i,
                            text=spec["text"],
                            answer=result["reply"]["reply"],
                            factual=None,
                            useful=None,
                            repeated=None,
                        )
                    )
                if result["reply"]["products"]:
                    previous = result["reply"]["products"]
            bad = [m for m, v in metrics.items() if not v]
            if bad:
                passed = False
                failures.append(
                    dict(
                        id=row["id"], run=row["run"], turn=i, failed=bad, error=result.get("error")
                    )
                )
            for m, v in metrics.items():
                counts[m] += 1
                passes[m] += int(v)
        outcomes.setdefault(row["id"], []).append(passed)
        for bucket in ("all", row["split"], row["group"]):
            groups[bucket] += 1
            success[bucket] += int(passed)
    latency.sort()

    def quantile(p):
        return latency[math.ceil(len(latency) * p) - 1] if latency else None

    def rates(total, correct):
        return {
            k: {"passed": correct[k], "n": n, "rate": round(correct[k] / n, 4)}
            for k, n in total.items()
        }

    repeat_sets = [v for v in outcomes.values() if len(v) > 1]
    totals = {
        "model_calls": costs["structured"] + costs["generate"],
        "tool_calls": costs["search_products"] + costs["recommendations"] + costs["get_product"],
        "time_ms": sum(latency),
    }
    if usage_turns:
        totals.update(input_tokens=costs["input_tokens"], output_tokens=costs["output_tokens"])
    summary = dict(
        turns=len(latency),
        token_usage_turns=usage_turns,
        model_calls_per_turn=round(totals["model_calls"] / len(latency), 3) if latency else None,
        exact_repeated_question_rate=repeats / len(latency) if latency else None,
        local_decisions=local,
        local_rate=local / len(phases["understand"]) if phases.get("understand") else None,
        phases={
            k: {
                "n": len(v),
                "p50_ms": sorted(v)[math.ceil(len(v) * 0.5) - 1],
                "p95_ms": sorted(v)[math.ceil(len(v) * 0.95) - 1],
            }
            for k, v in phases.items()
        },
        total=totals,
        per_success={
            k: round(v / success["all"], 2) if success["all"] else None for k, v in totals.items()
        },
        repeated_tasks=len(repeat_sets),
        inconsistent_tasks=sum(len(set(v)) > 1 for v in repeat_sets),
        costs=dict(costs),
        code=meta["code"],
        planned=planned,
        completed=len(rows),
        model=meta["model"],
        commit=meta["commit"],
        catalogs=sorted(catalogs),
        tasks=rates(groups, success),
        checks=rates(counts, passes),
        p50_ms=quantile(0.5),
        p95_ms=quantile(0.95),
        pending_reviews=len(manual),
        failures=failures,
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (folder / "pending.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manual), encoding="utf8"
    )
    flows = ["# 对话决策记录", ""]
    for row in rows:
        flows.extend([f"## {row['id']} · {row['run']}", "", "```mermaid", "flowchart LR"])
        for idx, turn in enumerate(row["results"], 1):
            action = next(
                (s["action"] for s in turn.get("steps", []) if s["name"] == "plan"), "unknown"
            )
            before = turn.get("before", {})
            changed = ", ".join(
                sorted(k for k, v in turn.get("goal", {}).items() if before.get(k) != v)
            )
            calls = " → ".join(e["name"] for e in turn["events"]) or "local"
            flows.append(
                f'T{idx}["第 {idx} 轮"] --> A{idx}["{action}"] --> C{idx}["{calls}"] --> G{idx}["{changed or "沿用条件"}"]'
            )
            if idx > 1:
                flows.append(f"G{idx - 1} --> T{idx}")
        flows.extend(["```", ""])
    (folder / "flows.md").write_text("\n".join(flows), encoding="utf8")
    lines = [
        "# Pilot 评估",
        "",
        f"已执行 {len(rows)} / {planned} 个任务，待人工复核 {len(manual)} 轮。",
        f"每轮耗时 P50 {quantile(0.5)} ms，P95 {quantile(0.95)} ms。",
        "",
        f"模型调用 {totals['model_calls']} 次，商品工具调用 {totals['tool_calls']} 次。共 {usage_turns} 轮记录 token 用量。",
        f"重复执行 {len(repeat_sets)} 个任务，其中 {summary['inconsistent_tasks']} 个任务的通过结果有变化。",
        "",
        "| 分组或检查项 | 通过 | 样本 | 通过率 |",
        "|---|---:|---:|---:|",
    ]
    for section in ("tasks", "checks"):
        for k, v in summary[section].items():
            lines.append(f"| {k} | {v['passed']} | {v['n']} | {v['rate']:.1%} |")
    lines += ["", "## 失败定位", ""] + [
        f"- {r['id']} 第 {r['run'] + 1} 次第 {r['turn']} 轮 {'、'.join(r['failed'])}"
        for r in failures
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return summary


def evaluate_tasks(tasks_path: Path, output_path: Path) -> None:
    asyncio.run(capture(output_path, list(load(tasks_path))))
    report(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--split", choices=["dev", "holdout", "blind"])
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--safety", action="store_true")
    args = parser.parse_args()
    if args.safety:
        from aislepilot.evaluation.safety import evaluate

        result = asyncio.run(evaluate(args.folder))
        print(result)
        raise SystemExit(int(bool(result["failures"])))
    if not args.report:
        rank = None
        if args.snapshot:
            from aislepilot.evaluation.snapshot import Snapshot

            rank = Snapshot(args.snapshot)
        rows = [
            t
            for t in (
                load(Path(__file__).with_name("blind.jsonl")) if args.split == "blind" else tasks()
            )
            if (not args.split or t["split"] == args.split)
            and (not args.ids or t["id"] in args.ids)
        ]
        if not rows or args.repeat < 1:
            parser.error("Select at least one task and one run")
        asyncio.run(capture(args.folder, rows, args.repeat, rank))
    print(report(args.folder)["tasks"])
