"""Capture only evaluation sessions and replay their external calls."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

from aislepilot.agent.loop import AgentLoop
from aislepilot.config import Settings
from aislepilot.evaluation.tasks import tasks
from aislepilot.events import sink
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionStore
from aislepilot.models.provider import OllamaModelClient
from aislepilot.schemas.chat import ChatRequest


def plain(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, type):
        return obj.__name__
    if isinstance(obj, (tuple, list)):
        return [plain(item) for item in obj]
    return obj


class Recorder:
    def __init__(self, target, events):
        self.target = target
        self.events = events

    def __getattr__(self, name):
        method = getattr(self.target, name)

        async def trace(*args, **kwargs):
            start = time.perf_counter()
            event = {
                "call_id": len(self.events) + 1,
                "name": name,
                "args": plain(args),
                "kwargs": kwargs,
            }
            self.events.append(event)
            try:
                result = await method(*args, **kwargs)
                event["result"] = plain(result)
                return result
            except Exception as exc:
                event["error"] = type(exc).__name__
                if isinstance(exc, httpx.HTTPStatusError):
                    event["status"] = exc.response.status_code
                raise
            finally:
                event["ms"] = round((time.perf_counter() - start) * 1000)

        return trace


async def capture(out: Path, rows=None, repeat=1, rank=None, *, model=None, settings=None):
    import asyncio

    cfg = settings or Settings()
    model = model or OllamaModelClient(cfg)
    rank = rank or RankClient(str(cfg.rank_base_url), cfg.tool_timeout_seconds, cfg.service_secret)
    out.mkdir(exist_ok=True, parents=True)
    rows = tasks() if rows is None else rows
    root = Path(__file__).parents[3]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unversioned"
    sources = sorted(Path(__file__).parents[1].rglob("*.py"))
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    meta = {
        "commit": commit,
        "code": digest,
        "settings": cfg.model_dump(
            include={
                "model_timeout_seconds",
                "max_tool_calls",
                "tool_timeout_seconds",
                "native_recovery",
                "single_pass",
                "fast_path",
                "clarification",
                "planner",
                "router_model",
                "keep_alive",
            }
        ),
        "retrieval": {
            k: os.getenv(k)
            for k in (
                "PILOT_RERANK",
                "PILOT_EMBEDDING_DIR",
                "PILOT_CROSS_ENCODER_DIR",
                "PILOT_REVIEWS_DB",
            )
        },
        "snapshot": getattr(rank, "fingerprint", None),
        "model": cfg.model_name,
        "rank": type(rank).__name__,
        "tasks": rows,
        "repeat": repeat,
    }
    path = out / "run.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != meta:
        raise ValueError("Choose a fresh output directory for changed inputs")
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    log = out / "traces.jsonl"
    done = {(r["id"], r["run"]) for r in load(log)}
    for run in range(repeat):
        for task in rows:
            if (task["id"], run) in done:
                continue
            store = SessionStore()
            record = {**task, "run": run, "results": []}
            for turn in task["turns"]:
                events = []
                agent = AgentLoop(Recorder(model, events), Recorder(rank, events), cfg)
                start = time.perf_counter()
                result = {"events": events, "steps": []}

                def observe(name, data, row=result, started=start):
                    row["steps"].append(
                        {"name": name, "ms": round((time.perf_counter() - started) * 1000), **data}
                    )

                token = sink.set(observe)
                record["results"].append(result)
                try:
                    async with asyncio.timeout(cfg.model_timeout_seconds):
                        async with store.conversation("eval") as state:
                            result["before"] = plain(state.goal)
                            reply = await agent.run(ChatRequest(message=turn["text"]), state)
                            result.update(reply=plain(reply), goal=plain(state.goal))
                except Exception as exc:
                    result["error"] = type(exc).__name__
                finally:
                    sink.reset(token)
                result["ms"] = round((time.perf_counter() - start) * 1000)
                if "error" in result:
                    break
            with log.open("a", encoding="utf8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            from aislepilot.evaluation.runner import report

            done.add((task["id"], run))
            if len(done) % 100 == 0 or len(done) == len(rows) * repeat:
                report(out)
                print(len(done), "tasks", flush=True)


def load(path):
    if path.exists():
        with path.open(encoding="utf8") as file:
            for line in file:
                yield json.loads(line)


if __name__ == "__main__":
    import asyncio
    import sys

    asyncio.run(capture(Path(sys.argv[1])))
