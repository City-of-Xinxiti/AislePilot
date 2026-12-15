"""Replay local shopping turns through the gateway with disposable visitor IDs."""

import json
import sqlite3
import sys
import time
import uuid
from pathlib import Path

import httpx

sessions = [
    [
        "给我找几款适合通勤的入耳式耳机，轻便一点的",
        "换一批",
        "再换一批",
        "这一批第一款和最开始推荐的第一款相比，哪个更轻？",
    ],
    ["找一款带麦克风的耳机，打游戏用"],
    ["帮我找个麦克风，预算1.5万元"],
    [
        "买个耳机",
        "平时一般通勤用，不喜欢头戴式的，轻便一点的最好",
        "可是我说的是我不喜欢头戴式的啊",
    ],
]


def replay(out, root):
    with (
        httpx.Client(trust_env=False, timeout=130) as client,
        out.open("w", encoding="utf8") as file,
    ):
        for n, turns in enumerate(sessions):
            visitor = {"X-Aisle-Visitor": str(uuid.uuid4())}
            sid = None
            try:
                for m in turns:
                    t = time.monotonic()
                    res = client.post(
                        root + "/chat", headers=visitor, json=dict(message=m, session_id=sid)
                    )
                    if res.status_code != 200:
                        print(res.status_code, res.text[:160])
                        break
                    data = res.json()
                    sid = data["session_id"]
                    with sqlite3.connect(
                        "file:data/processed/pilot.sqlite3?mode=ro", uri=True
                    ) as db:
                        saved = db.execute("select state from chats where sid=?", (sid,)).fetchone()
                    row = dict(
                        goal=json.loads(saved[0])["goal"] if saved else None,
                        task=n,
                        text=m,
                        seconds=round(time.monotonic() - t, 2),
                        reply=data["reply"],
                        products=data["products"],
                    )
                    print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
                    print(n, row["seconds"], [p["product_id"] for p in row["products"]], flush=True)
            finally:
                if sid:
                    client.delete(root + "/sessions/" + sid, headers=visitor).raise_for_status()


def validate(path):
    from aislepilot.catalog_quality import eligible
    from aislepilot.schemas.catalog import Product
    from aislepilot.verification import verify

    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if [r["text"] for r in rows] != [m for turns in sessions for m in turns]:
        raise ValueError("Incomplete replay")
    cards = [[Product.model_validate(p) for p in r["products"]] for r in rows]

    def ids(group):
        return {p.product_id for p in group}

    def valid_audio(batch):
        known_errors = {
            "B0007W6TVK",
            "B008BKNZ1W",
            "B00A29ZND8",
            "B09Y5XRR34",
            "B0919XP9D6",
            "B07BS25WFM",
            "B00DNG5AL2",
        }
        return (
            bool(batch)
            and ids(batch).isdisjoint(known_errors)
            and all(eligible(p, "headphones") for p in batch)
        )

    checks = {
        "in_ear": all(
            valid_audio(g) and all(verify(p, "in-ear").status == "supported" for p in g)
            for g in cards[:3]
        ),
        "different": len(ids(sum(cards[:3], []))) == sum(map(len, cards[:3])),
        "history": bool(cards[0] and cards[2])
        and len(ids(cards[3])) == 2
        and ids(cards[3]) == ids([cards[0][0], cards[2][0]]),
        "headset": valid_audio(cards[4])
        and all(verify(p, "built-in mic").status == "supported" for p in cards[4]),
        "budget": (rows[5].get("goal") or {}).get("max_price") == 15000
        and (rows[5].get("goal") or {}).get("currency") == "CNY",
        "commute": all(
            valid_audio(g) and all(verify(p, "over-ear").status == "unsupported" for p in g)
            for g in cards[-2:]
        ),
    }
    print(checks)
    return checks


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if "--report" not in sys.argv:
        replay(path, "http://127.0.0.1:5173/api/pilot/v1")
    if not all(validate(path).values()):
        raise SystemExit(1)
