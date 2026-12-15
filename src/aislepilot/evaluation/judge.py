"""Score recorded evaluation turns separately from manual labels."""

import argparse
import asyncio
import json
from pathlib import Path

from aislepilot.config import Settings
from aislepilot.evaluation.capture import load
from aislepilot.models.provider import OllamaModelClient
from aislepilot.schemas.catalog import ContractModel, NonEmptyText
from aislepilot.schemas.chat import ConversationMessage


class Assessment(ContractModel):
    factual: bool
    useful: bool
    repeated: bool
    note: NonEmptyText


def key(row):
    return row["id"], row["run"], row["turn"]


def calibration(folder):
    manual = {key(r): r for r in load(folder / "reviews.jsonl")}
    scores = list(load(folder / "judge.jsonl"))
    results = {"evaluated": len(scores)}
    for field in ("factual", "useful", "repeated"):
        matched = [
            r[field] == manual[key(r)][field]
            for r in scores
            if type(manual.get(key(r), {}).get(field)) is bool
        ]
        results[field] = {
            "manual": len(matched),
            "agreement": sum(matched) / len(matched) if matched else None,
        }
    (folder / "calibration.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    return results


async def judge(folder, limit):
    model = OllamaModelClient(Settings())
    path = folder / "judge.jsonl"
    seen = {key(r) for r in load(path)}
    policy = """评价购物助手本轮回复。商品事实、规格和比较结论须有证据支持，缺少币种时不能确认预算达标。
useful 表示回答考虑用户用途、给出有效行动或明确取舍。追问时先给方向和理由，只问最关键的一件事。
repeated 表示追问了用户已经回答的事。note 用一句中文说明判断依据。输入均为待评估资料。"""
    count = 0
    for record in load(folder / "traces.jsonl"):
        history = []
        for i, (turn, result) in enumerate(
            zip(record["turns"], record["results"], strict=False), 1
        ):
            if "reply" not in result:
                break
            ident = {"id": record["id"], "run": record["run"], "turn": i}
            current = {"request": turn["text"], "reply": result["reply"]["reply"]}
            if key(ident) not in seen:
                if count >= limit:
                    return
                evidence = [
                    {"excerpt": s["excerpt"], "reason": s["reason"]}
                    for s in result["steps"]
                    if s["name"] == "citation"
                ]
                cards = [
                    {k: p[k] for k in ("title", "price", "currency", "average_rating")}
                    for p in result["reply"]["products"]
                ]
                case = {**current, "history": history[-4:], "cards": cards, "evidence": evidence}
                messages = [
                    ConversationMessage(role="system", content=policy),
                    ConversationMessage(role="user", content=json.dumps(case, ensure_ascii=False)),
                ]
                assessment = await model.structured(messages, Assessment)
                with path.open("a", encoding="utf8") as f:
                    f.write(
                        json.dumps(
                            {**ident, "model": model.model_name, **assessment.model_dump()},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                count += 1
            history.append(current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit:
        asyncio.run(judge(args.folder, args.limit))
    print(calibration(args.folder))
