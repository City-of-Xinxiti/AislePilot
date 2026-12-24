"""Read-only tool policy shared by product tools and stdio."""

import asyncio
import hashlib
import logging
import time
from uuid import uuid4

import httpx

from aislepilot.events import emit
from aislepilot.integrations.identity import correlation, principal

READS = {"search_products", "get_product", "recommendations", "compare_products"}
log = logging.getLogger("aislepilot")


class Policy:
    def __init__(self, limit, timeout, allowed=None, settings=None):
        from aislepilot.memory.backend import shared

        self.dsn = settings.database_path if settings and shared(settings.database_path) else None
        self.per_minute = settings.tool_quota_per_minute if settings else 30
        self.remaining = limit
        self.timeout = timeout
        self.allowed = READS if allowed is None else READS.intersection(allowed)

    async def call(self, name, fields, action):
        started = time.perf_counter()
        attempts = 0
        actor = hashlib.sha256((principal.get() or "local").encode()).hexdigest()[:24]
        status = "denied"
        try:
            if name not in self.allowed or self.remaining <= 0:
                raise httpx.DecodingError("Tool unavailable")
            self.remaining -= 1
            status = "error"
            async with asyncio.timeout(self.timeout):
                for attempt in range(2):
                    if self.dsn:
                        from aislepilot.tools.quota import spend

                        if not await spend(self.dsn, actor, self.per_minute):
                            status = "quota"
                            raise httpx.DecodingError("Tool quota reached")
                    attempts += 1
                    try:
                        result = await action()
                        status = "ok"
                        return result
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        if attempt or self.remaining <= 0:
                            raise
                        self.remaining -= 1
        finally:
            record = dict(
                tool=name,
                version=1,
                call_id=uuid4().hex,
                request=correlation.get(),
                actor=actor,
                fields=sorted(fields),
                attempts=attempts,
                remaining=self.remaining,
                status=status,
                duration=round((time.perf_counter() - started) * 1000, 2),
            )
            log.info("tool=%s", record)
            emit("audit", **record)
            if self.dsn:
                from aislepilot.tools.quota import audit

                await audit(self.dsn, record)


class Catalog:
    def __init__(self, rank, policy):
        self.rank = rank
        self.policy = policy

    def __getattr__(self, name):
        async def invoke(*args, **kwargs):
            fields = set(kwargs)
            if args and hasattr(args[0], "model_dump"):
                fields.update(args[0].model_dump(exclude_none=True))
            return await self.policy.call(
                name, fields, lambda: getattr(self.rank, name)(*args, **kwargs)
            )

        return invoke
