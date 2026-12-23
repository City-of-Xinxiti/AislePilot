"""Persist aggregate usage and tool decisions for shared installations."""

import json
import logging
import time
from functools import wraps
from uuid import NAMESPACE_URL, uuid4, uuid5

from aislepilot.events import observer
from aislepilot.memory.backend import shared


def measured(reply):
    @wraps(reply)
    async def run(self, request, visitor=None, key=None):
        if not self.settings.commerce_metrics or not shared(self.store.path):
            return await reply(self, request, visitor, key)
        started = time.perf_counter()
        old = observer.get()
        audits = []
        usage = []

        def capture(name, data):
            if old:
                old(name, data)
            if name == "audit":
                audits.append(
                    {k: data.get(k) for k in ("tool", "status", "duration", "attempts", "call_id")}
                )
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
                        """insert into commerce_metrics(id,surface,version,category,actor,latency,items,successful,cost)
                    values(%s,'agent',%s,'',%s,%s,%s,%s,%s) on conflict do nothing""",
                        (
                            rid,
                            self.settings.model_name,
                            visitor,
                            elapsed,
                            len(response.products) if response else 0,
                            response is not None,
                            sum(usage),
                        ),
                    )
                    for record in audits:
                        await db.execute(
                            "insert into rank_audit(action,details) values('tool',%s::jsonb)",
                            (json.dumps(record),),
                        )
            except Exception:
                logging.getLogger("aislepilot").warning("Conversation metrics unavailable")

    return run
