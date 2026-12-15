"""Measure status, content, product and completion latency through the local gateway."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import httpx


async def probe(client, message):
    marks = {}
    start = time.perf_counter()
    sid = None
    event = ""
    async with client.stream(
        "POST",
        "/api/pilot/v1/chat",
        headers={"Accept": "text/event-stream", "Idempotency-Key": uuid4().hex},
        json={"message": message},
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            if not line.startswith("data:"):
                continue
            data = json.loads(line[5:])
            if event == "error":
                raise ValueError(data["message"])
            if event == "done":
                sid = data["session_id"]
            if event == "products" and not data.get("items"):
                continue
            if event == "delta" and not data.get("text", "").strip():
                continue
            marks.setdefault(event, round((time.perf_counter() - start) * 1000))
    if not sid or "delta" not in marks:
        raise ValueError("Incomplete stream")
    (await client.delete("/api/pilot/v1/sessions/" + sid)).raise_for_status()
    return marks


def summarize(rows):
    results = {}
    for name in ("status", "delta", "products", "done"):
        values = sorted(item[name] for item in rows if name in item)
        if values:
            results[name] = {
                "samples": len(values),
                "p50_ms": values[math.ceil(len(values) * 0.5) - 1],
                "p95_ms": values[math.ceil(len(values) * 0.95) - 1],
            }
    return results


async def run(base, rounds, concurrency, messages):
    clients = [
        httpx.AsyncClient(
            base_url=base, trust_env=False, timeout=130, headers={"X-Aisle-Visitor": str(uuid4())}
        )
        for _ in range(concurrency)
    ]
    rows = []
    try:
        for i in range(rounds):
            message = messages[i % len(messages)]
            batch = await asyncio.gather(*(probe(client, message) for client in clients))
            rows.extend(batch)
    finally:
        await asyncio.gather(*(client.aclose() for client in clients))
    return {
        "concurrency": concurrency,
        "messages": messages,
        "results": rows,
        "summary": summarize(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--base", default="http://127.0.0.1:18090")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument(
        "--messages",
        nargs="+",
        default=["想买个麦克风，平时打游戏，偶尔录歌", "帮我找几款耳机", "找麦克风，预算200美元"],
    )
    args = p.parse_args()
    if min(args.rounds, args.concurrency) < 1:
        p.error("Choose positive rounds and concurrency")
    result = asyncio.run(run(args.base, args.rounds, args.concurrency, args.messages))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(result["summary"])
