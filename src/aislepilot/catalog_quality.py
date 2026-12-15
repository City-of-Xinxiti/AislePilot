"""Derived catalog data, keyed by the exact source version and identity."""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/processed"
RAW = ROOT.parents[2] / "data/raw/amazon_reviews_2023/metadata"
INDEX = ROOT / "categories.sqlite3"
CATEGORIES = {
    "headphones": r"headphones?|earphones?|headsets?|earbuds?|in.ear|earbuds|earpieces?",
    "microphone": r"microphones?|mics?",
    "guitar": r"guitars?",
    "shampoo": r"shampoos?",
    "conditioner": r"conditioners?",
    "lipstick": r"lipsticks?",
    "ice maker": r"ice makers?",
    "coffee maker": r"coffee (?:machines?|makers?)",
}


def category_evidence(row):
    details = row.get("details") or {}
    if isinstance(details, dict):
        for field, kind in [
            ("Number of Keyboard Keys", "Keyboard"),
            ("Number of Strings", "String Instrument"),
            ("Guitar Pickup Configuration", "Guitar"),
        ]:
            if details.get(field):
                return kind
    return (row.get("categories") or [""])[-1]


def build(root=RAW, index=INDEX):
    index.parent.mkdir(parents=True, exist_ok=True)
    tmp = index.with_suffix(".building")
    with closing(sqlite3.connect(tmp)) as db:
        db.executescript("""drop table if exists items;
          create table items(dataset text,version integer,rownum integer,pid text,leaf text,primary key(dataset,rownum)) without rowid;
          create table if not exists images(url text primary key,label text,confidence real);""")
        for file in root.glob("meta_*.jsonl"):
            version = file.stat().st_mtime_ns
            with file.open("rb") as fh:
                for n, line in enumerate(fh, 1):
                    r = json.loads(line)
                    leaf = category_evidence(r)
                    if isinstance(leaf, str) and (
                        leaf or re.search(CATEGORIES["headphones"], r.get("title") or "", re.I)
                    ):
                        db.execute(
                            "insert into items values(?,?,?,?,?)",
                            (file.name, version, n, r.get("parent_asin"), leaf),
                        )
        if index.is_file():
            db.execute("attach database ? as previous", (str(index),))
            db.execute("insert or replace into images select * from previous.images")
        db.commit()
        print(db.execute("select dataset,count(*) from items group by dataset").fetchall())
    tmp.replace(index)


def lookup(p):
    source = p.source
    file = Path(os.getenv("PILOT_METADATA_DIR", RAW)) / Path(source.dataset).name
    if INDEX.exists() and file.is_file() and source.record_id.isdecimal():
        with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as db:
            item = db.execute(
                "select leaf from items where dataset=? and version=? and rownum=? and pid=?",
                (source.dataset, file.stat().st_mtime_ns, source.record_id, p.product_id),
            ).fetchone()
            image = None
            if p.images:
                image = db.execute(
                    "select label from images where url=? and confidence>=0.90",
                    (str(p.images[0].large),),
                ).fetchone()
            return item[0] if item else None, image[0] if image else None
    return None, None


def eligible(p, category):
    if category == "headphones":
        from aislepilot.agent.headphones import catalog_match

        return catalog_match(p)
    if category not in CATEGORIES:
        return True
    leaf, _ = lookup(p)
    if (
        leaf
        and not re.search(CATEGORIES[category], leaf, re.I)
        and any(re.search(rx, leaf, re.I) for rx in CATEGORIES.values())
    ):
        return False
    if category == "microphone" and re.search(
        r"\b(?:headphones?|earbuds?|microphone (?:stand|arm|cover|adapter|holder|clip)|pop filter for|cable for)\b",
        p.title.split(" with ")[0],
        re.I,
    ):
        return False
    if category == "guitar" and re.search(
        r"\bguitar (?:picks?|strings?|capo|stands?|case|strap|bag|tuner)\b",
        p.title.split(" with ")[0],
        re.I,
    ):
        return False
    return True


if __name__ == "__main__":
    build()
