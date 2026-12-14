"""Build an offline review index with source offsets and aggregate aspect opinions."""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

ASPECTS = {
    "sound": r"sound|voice|noise|audio",
    "connection": r"bluetooth|connection|usb",
    "comfort": r"comfort|fit|skin",
    "durability": r"durab\w*|broke|broken|lasted",
    "cleaning": r"clean\w*|wash\w*",
    "size": r"size|portable|compact",
}


def opinions(text):
    for sentence in re.split(r"[.!?\n;]", text):
        for aspect, pattern in ASPECTS.items():
            if not re.search(r"\b(?:" + pattern + r")\b", sentence, re.I):
                continue
            negative = re.search(
                r"\b(poor|bad|broke|broken|terrible|uncomfortable|not good|failed|noisy|irritating)\b",
                sentence,
                re.I,
            )
            positive = re.search(
                r"\b(great|excellent|good|comfortable|love|durable|perfect|amazing)\b",
                re.sub("not good", "", sentence, flags=re.I),
                re.I,
            )
            if bool(positive) != bool(negative):
                yield aspect, 1 if positive else -1


def build(path, files, limit=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS opinions(product TEXT, aspect TEXT, sign INTEGER, source TEXT, line INTEGER, UNIQUE(source,line,aspect,sign))"
        )
        for file in files:
            db.execute("DELETE FROM opinions WHERE source=?", (file.name,))
            with file.open(encoding="utf8") as f:
                for i, line in enumerate(f, 1):
                    if limit and i > limit:
                        break
                    row = json.loads(line)
                    db.executemany(
                        "INSERT OR IGNORE INTO opinions VALUES(?,?,?,?,?)",
                        [
                            (row["parent_asin"], a, v, file.name, i)
                            for a, v in opinions(row.get("text") or "")
                        ],
                    )
        db.execute("CREATE INDEX IF NOT EXISTS review_product ON opinions(product)")


def aggregate(product, path=None):
    path = path or os.getenv("PILOT_REVIEWS_DB")
    if not path or not Path(path).is_file():
        return {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT aspect,sign,source,line FROM opinions WHERE product=?", (product,)
        ).fetchall()
    counts = Counter((a, v) for a, v, _, _ in rows)
    return {
        a: {
            "positive": counts[a, 1],
            "negative": counts[a, -1],
            "conflict": bool(counts[a, 1] and counts[a, -1]),
            "samples": [[source, i] for name, v, source, i in rows if name == a][:3],
        }
        for a in ASPECTS
        if counts[a, 1] + counts[a, -1]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    build(args.path, args.files, args.limit)
