"""Minute buckets shared by Pilot workers and tool transports."""

import json
import logging

import httpx


async def spend(dsn, actor, limit):
    import psycopg

    try:
        async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=2) as db:
            result = await db.execute(
                """insert into tool_quota as q values(%s,floor(extract(epoch from clock_timestamp())/60),1)
              on conflict(actor) do update set minute=excluded.minute,
              used=case when q.minute<excluded.minute then 1 else q.used+1 end
              where q.minute<excluded.minute or q.used<%s returning used""",
                (actor, limit),
            )
            return await result.fetchone() is not None
    except psycopg.Error as exc:
        raise httpx.DecodingError("Tool quota unavailable") from exc


async def audit(dsn, record):
    import psycopg

    try:
        async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=2) as db:
            await db.execute(
                "insert into rank_audit(action,details) values('tool',%s::jsonb)",
                (json.dumps(record),),
            )
    except psycopg.Error:
        logging.getLogger("aislepilot").warning("Tool audit unavailable")
