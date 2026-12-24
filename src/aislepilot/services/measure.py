"""Persist aggregate usage and tool decisions for shared installations."""

import hashlib
import logging
import time
from functools import cache, wraps
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from aislepilot.events import observer
from aislepilot.memory.backend import shared


@cache
def prompt_version():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in [
        *sorted((root / "agent").glob("*.py")),
        root / "models/provider.py",
        root / "schemas/chat.py",
    ]:
        h.update(file.read_bytes())
    return h.hexdigest()[:12]


def measured(reply):
    @wraps(reply)
    async def run(self, request, visitor=None, key=None):
        if not self.settings.commerce_metrics or not shared(self.store.path):
            return await reply(self, request, visitor, key)
        started = time.perf_counter()
        old = observer.get()
        models = []
        usage = []

        def capture(name, data):
            if old:
                old(name, data)
            if name == "model_call":
                models.append(data["model"])
            if name == "usage":
                usage.append((data.get("prompt") or 0) + (data.get("completion") or 0))

        token = observer.set(capture)
        response = None
        try:
            response = await reply(self, request, visitor, key)
            return response
        finally:
            observer.reset(token)
            elapsed = (time.perf_counter() - started) * 1000
            try:
                import psycopg

                rid = (
                    uuid5(NAMESPACE_URL, f"{visitor}/{key}").hex if visitor and key else uuid4().hex
                )
                async with await psycopg.AsyncConnection.connect(
                    self.store.path, connect_timeout=2
                ) as db:
                    await db.execute(
                        """insert into commerce_metrics(id,surface,version,category,actor,latency,items,successful,cost,prompt_version)
                    values(%s,'agent',%s,'',%s,%s,%s,%s,%s,%s) on conflict do nothing""",
                        (
                            rid,
                            "+".join(sorted(set(models))) or self.settings.model_name,
                            visitor,
                            elapsed,
                            len(response.products) if response else 0,
                            response is not None,
                            sum(usage),
                            prompt_version() if models else "rules",
                        ),
                    )
            except Exception:
                logging.getLogger("aislepilot").warning("Conversation metrics unavailable")

    return run
