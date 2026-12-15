"""Compute paired outcomes on shared tasks, runs and automatic checks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from aislepilot.evaluation.capture import load
from aislepilot.evaluation.runner import checks


def outcomes(folder):
    rows = {}
    for row in load(folder / "traces.jsonl"):
        key = row["id"], row["run"]
        if key in rows:
            raise ValueError(f"Duplicate observation {key}")
        passed = len(row["results"]) == len(row["turns"])
        previous = []
        failures = []
        catalogs = set()
        for i, (turn, result) in enumerate(zip(row["turns"], row["results"], strict=False), 1):
            for event in result["events"]:
                catalog = event.get("result", {}).get("catalog_id")
                if catalog:
                    catalogs.add(catalog)
            metrics = checks(turn, result, previous)
            # Early recordings have no structured citation events.
            metrics.pop("citation", None)
            for name, ok in metrics.items():
                if not ok:
                    failures.append(f"{i}.{name}")
                    passed = False
            shown = result.get("reply", {}).get("products", [])
            if shown:
                previous = shown
        rows[key] = dict(
            task={k: row[k] for k in ("id", "group", "split", "turns")},
            passed=passed,
            failed=failures,
            catalogs=catalogs,
            shown=[len(r.get("reply", {}).get("products", [])) for r in row["results"]],
        )
    return rows


def compare(left, right):
    a, b = outcomes(left), outcomes(right)
    groups = defaultdict(list)
    changes = []
    coverage = []
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("No shared observations")
    for key in shared:
        x, y = a[key], b[key]
        if x["task"] != y["task"]:
            raise ValueError(f"Task content changed for {key}")
        if x["catalogs"] and y["catalogs"] and x["catalogs"] != y["catalogs"]:
            raise ValueError(f"Catalog changed for {key}")
        for i, (old, new) in enumerate(zip(x["shown"], y["shown"], strict=False), 1):
            if bool(old) != bool(new):
                coverage.append(dict(id=key[0], run=key[1], turn=i, before=old, after=new))
        for group in ("all", x["task"]["split"], x["task"]["group"]):
            groups[group].append((x["passed"], y["passed"]))
        if x["passed"] != y["passed"]:
            changes.append(dict(id=key[0], run=key[1], before=x["failed"], after=y["failed"]))
    summary = {}
    for group, pairs in groups.items():
        summary[group] = dict(
            n=len(pairs),
            before=sum(x for x, y in pairs),
            after=sum(y for x, y in pairs),
            gained=sum(y and not x for x, y in pairs),
            lost=sum(x and not y for x, y in pairs),
        )
    return dict(
        baseline=left.name,
        candidate=right.name,
        only_baseline=len(a) - len(shared),
        only_candidate=len(b) - len(shared),
        groups=summary,
        changes=changes,
        coverage_changes=coverage,
    )


def write(left, right):
    result = compare(left, right)
    (right / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    lines = [
        "# 同任务自动评估",
        "",
        f"基线 `{left.name}`，候选 `{right.name}`。按任务和重复序号配对，单独评估引用和人工标签。",
        f"仅基线执行 {result['only_baseline']} 项，仅候选执行 {result['only_candidate']} 项。",
        "",
        "| 分组 | 配对数 | 基线通过 | 候选通过 | 改善 | 退步 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["groups"].items():
        lines.append("| " + name + " | " + " | ".join(map(str, values.values())) + " |")
    lines.extend(["", "## 通过结果变化", "", "数字表示对话轮次。", ""])
    for item in result["changes"]:
        notes = ["、".join(item[k]) or "通过" for k in ("before", "after")]
        lines.append(f"- {item['id']} 第 {item['run'] + 1} 次 {' → '.join(notes)}")
    lines += ["", "## 商品有无变化", ""]
    for row in result["coverage_changes"]:
        lines.append(f"- {row['id']} 第 {row['turn']} 轮 {row['before']} → {row['after']} 件")
    (right / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return result["groups"]["all"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(write(args.baseline, args.candidate))
