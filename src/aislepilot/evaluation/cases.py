"""Searchable evaluation cases and exact model/catalog replay."""

import argparse
import asyncio
import hashlib
import json
import sqlite3
from pathlib import Path

import httpx

from aislepilot.agent.loop import AgentLoop
from aislepilot.config import Settings
from aislepilot.evaluation.capture import load, plain
from aislepilot.evaluation.runner import checks
from aislepilot.events import sink
from aislepilot.memory.store import SessionStore
from aislepilot.schemas.catalog import ProductResponse, RecommendationResponse, SearchResponse
from aislepilot.schemas.chat import ChatRequest, ModelTurn


class Tape:
    def __init__(self, events):
        self.events = list(events)

    def __getattr__(self, name):
        async def read(*args, **kwargs):
            index = next(
                (
                    i
                    for i, e in enumerate(self.events)
                    if (name, plain(args), kwargs) == (e["name"], e["args"], e["kwargs"])
                ),
                None,
            )
            if index is None:
                raise ValueError("Missing observation " + name)
            e = self.events.pop(index)
            if "error" in e:
                if "status" in e:
                    request = httpx.Request("GET", "http://replay.local")
                    raise httpx.HTTPStatusError(
                        e["error"],
                        request=request,
                        response=httpx.Response(e["status"], request=request),
                    )
                raise ValueError(e["error"])
            if name == "stream_answer":
                return e["result"]
            schema = (
                args[1]
                if name == "structured"
                else {
                    "get_product": ProductResponse,
                    "search_products": SearchResponse,
                    "recommendations": RecommendationResponse,
                    "generate": ModelTurn,
                }[name]
            )
            return schema.model_validate(e["result"])

        return read


async def replay(row, settings):
    store = SessionStore()
    failures = []
    previous = []
    for i, spec in enumerate(row["turns"]):
        tape = Tape(row["results"][i]["events"])
        steps = []
        token = sink.set(lambda name, data, steps=steps: steps.append(dict(name=name, **data)))
        try:
            async with store.conversation("eval") as state:
                response = await AgentLoop(tape, tape, settings).run(
                    ChatRequest(message=spec["text"]), state
                )
                observed = dict(
                    reply=plain(response),
                    events=row["results"][i]["events"],
                    goal=plain(state.goal),
                    steps=steps,
                )
                if tape.events:
                    failures.append([i + 1, "unused_calls"])
                failures.extend(
                    [i + 1, k] for k, v in checks(spec, observed, previous).items() if not v
                )
                if response.products:
                    previous = observed["reply"]["products"]
        finally:
            sink.reset(token)
    return failures


def ingest(db, folder):
    meta = json.loads((folder / "run.json").read_text())
    version = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
    for row in load(folder / "traces.jsonl"):
        previous = []
        for i, (spec, result) in enumerate(zip(row["turns"], row["results"], strict=False)):
            metrics = checks(spec, result, previous)
            previous = result.get("reply", {}).get("products") or previous
            for stage, ok in metrics.items():
                if ok:
                    continue
                key = f"{meta['code']}:{version}:{row['id']}:{row['run']}:{i + 1}:{stage}"
                db.execute(
                    "insert or ignore into cases values (?,?,?,?,?,?)",
                    (
                        key,
                        stage,
                        result.get("goal", {}).get("category", ""),
                        json.dumps(
                            {**row, "settings": meta.get("settings", {})}, ensure_ascii=False
                        ),
                        "",
                        "",
                    ),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("--ingest", type=Path)
    p.add_argument("--import-file", type=Path)
    p.add_argument("--find", default="")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--live", type=Path)
    p.add_argument("--resolve", nargs=3, metavar=("ID", "CAUSE", "VERSION"))
    args = p.parse_args()
    db = sqlite3.connect(args.db)
    db.execute(
        "create table if not exists cases(id text primary key,stage text,category text,payload text,cause text,version text)"
    )
    with db:
        if args.ingest:
            ingest(db, args.ingest)
        if args.import_file:
            for line in load(args.import_file):
                db.execute("insert or ignore into cases values (?,?,?,?,?,?)", line)
        if args.resolve:
            key, cause, version = args.resolve
            db.execute("update cases set cause=?,version=? where id=?", (cause, version, key))
    live = {}
    failed = 0
    for record in db.execute(
        "select * from cases where instr(id||stage||category||payload||cause||version,?)>0 order by id",
        (args.find,),
    ):
        row = json.loads(record[3])
        if args.live:
            live[row["id"]] = {k: row[k] for k in ("id", "group", "turns", "split")}
        elif args.replay:
            try:
                issues = asyncio.run(replay(row, Settings(**row["settings"])))
            except (IndexError, ValueError, RuntimeError, httpx.HTTPError) as exc:
                issues = [str(exc)]
            print(record[0], issues)
            target = int(record[0].rsplit(":", 2)[-2])
            failed += int(
                bool(record[-1])
                and any(
                    isinstance(issue, str)
                    or issue == [target, record[1]]
                    or issue[-1] == "unused_calls"
                    for issue in issues
                )
            )
        else:
            print(json.dumps(record, ensure_ascii=False))
    if live:
        from aislepilot.evaluation.capture import capture

        asyncio.run(capture(args.live, list(live.values())))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
