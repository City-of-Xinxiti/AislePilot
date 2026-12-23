"""Session database connection and visitor-scoped cross-worker serialization."""

import sqlite3
from contextlib import asynccontextmanager, closing, contextmanager


def shared(path):
    return str(path).startswith(("postgresql://", "postgres://"))


class Postgres:
    def __init__(self, dsn):
        import psycopg

        self.conn = psycopg.connect(dsn, connect_timeout=5)

    def execute(self, sql, params=()):
        return self.conn.execute(sql.replace("?", "%s"), params)

    def executescript(self, sql):
        self.conn.execute(sql)

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.conn.__exit__(*args)


def connect(path):
    return Postgres(path) if shared(path) else sqlite3.connect(path)


@asynccontextmanager
async def guard(path, visitor):
    if shared(path) and visitor:
        import psycopg

        async with await psycopg.AsyncConnection.connect(path, connect_timeout=5) as db:
            await db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (visitor,))
            yield
    else:
        yield


TABLES = {"chats": 3, "preferences": 2, "preference_metadata": 2, "checkpoints": 5}


@contextmanager
def transaction(path):
    with closing(connect(path)) as db, db:
        yield db


def snapshot(path):
    with transaction(path) as db:
        if shared(path):
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        else:
            db.execute("BEGIN")
        return {
            t: [
                list(row)
                for row in db.execute(
                    f"select {'owner,sid,state' if t == 'chats' else '*'} from {t} order by 1,2"
                )
            ]
            for t in TABLES
        }


def restore(path, data):
    if set(data) != set(TABLES):
        raise ValueError("Invalid table set")
    with transaction(path) as db:
        for table, size in TABLES.items():
            if db.execute(f"select 1 from {table} limit 1").fetchone():
                raise ValueError("Destination contains sessions")
            for row in data[table]:
                db.execute(
                    f"insert into {table}{'(owner,sid,state)' if table == 'chats' else ''} values ({','.join(['?'] * size)})",
                    tuple(row),
                )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from aislepilot.config import Settings
    from aislepilot.memory.store import SessionStore

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["backup", "restore", "verify"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    path = Settings().database_path
    SessionStore(path=path)
    if args.mode == "backup":
        args.file.touch(mode=0o600, exist_ok=False)
        args.file.write_text(json.dumps(snapshot(path)))
    else:
        data = json.loads(args.file.read_text())
        if args.mode == "restore":
            restore(path, data)
        if snapshot(path) != data:
            raise ValueError("Snapshot mismatch")
