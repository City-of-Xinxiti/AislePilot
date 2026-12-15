"""Offline CLIP catalog audit with content-addressed image cache."""

import argparse
import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from aislepilot.catalog_quality import RAW, ROOT
from aislepilot.evaluation.capture import load

LABELS = (
    "headphones",
    "in-ear earbuds",
    "microphone",
    "guitar",
    "violin",
    "electronic keyboard",
    "audio cable or adapter",
    "carrying case",
    "microphone stand",
    "coffee maker",
    "ice maker",
    "cosmetic bottle",
    "makeup brush",
    "lipstick",
    "shampoo bottle",
    "guitar strings",
    "instrument accessory kit",
)
HOST = "https://m.media-amazon.com/images/I/"
MODEL = ROOT / "models/clip-vit-base-patch32"
DB = ROOT / "visual.sqlite3"


def candidates(paths, scan):
    for file in paths:
        for row in load(file):
            for turn in row.get("results", [row]):
                yield from (
                    turn.get("reply", {}).get("products", [])
                    if isinstance(turn.get("reply"), dict)
                    else turn.get("products", [])
                )
                for event in turn.get("events", []):
                    if event["name"] == "search_products":
                        yield from event.get("result", {}).get("items", [])
    if scan:
        for file in sorted(RAW.glob("meta_*.jsonl")):
            with file.open("rb") as f:
                for line in f:
                    yield json.loads(line)


def fetch(client, url):
    from io import BytesIO

    from PIL import Image

    filename = url.removeprefix(HOST)
    if not url.startswith(HOST) or not re.fullmatch(r"[\w+.-]+\.jpg", filename):
        return None
    local = ROOT / "audit-images" / filename
    for retry in range(3):
        try:
            if local.is_file():
                data = local.read_bytes()
            else:
                response = client.get(url)
                response.raise_for_status()
                data = response.content
            with Image.open(BytesIO(data)) as im:
                im.verify()
            digest = hashlib.sha256(data).hexdigest()
            path = ROOT / "image-cache" / digest
            if not path.exists():
                path.write_bytes(data)
            return digest
        except (OSError, ValueError, httpx.HTTPError):
            time.sleep(0.3 * (retry + 1))
    return None


def classify(batch, session, tok):
    import numpy as np
    from PIL import Image, ImageOps

    pixels = []
    for digest in batch:
        with Image.open(ROOT / "image-cache" / digest) as image:
            image = ImageOps.fit(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
            x = np.asarray(image) / 255
            pixels.append(
                (
                    (x - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
                ).transpose(2, 0, 1)
            )
    prompts = ["a product photo of " + x for x in LABELS] + list(batch.values())
    tokens = tok.encode_batch(prompts)
    scores = session.run(
        ["logits_per_image"],
        {
            "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
            "pixel_values": np.asarray(pixels, dtype=np.float32),
        },
    )[0]
    for i, digest in enumerate(batch):
        values = scores[i, : len(LABELS)]
        order = np.argsort(-values)
        yield (
            digest,
            LABELS[order[0]],
            float(values[order[0]] - values[order[1]]),
            float(scores[i, len(LABELS) + i]),
        )


def calibrate(db, annotations):
    """Validate the visual margin on labeled conflicts per category."""
    from aislepilot.catalog_quality import CATEGORIES

    truth = {(a["url"], a["category"]): a for a in annotations}
    grouped = {}
    for url, title, version, label, margin, sim in db.execute(
        "select url,title,version,label,margin,similarity from audit"
    ):
        for category, rx in CATEGORIES.items():
            if not re.search(r"\b(?:" + rx + r")\b", title, re.I):
                continue
            supported = {
                "headphones": {"headphones", "in-ear earbuds"},
                "microphone": {"microphone", "microphone stand"},
                "shampoo": {"shampoo bottle", "cosmetic bottle"},
            }
            if label in supported.get(category, {category}):
                continue
            grouped.setdefault((category, version), []).append((url, title, margin, sim))
    db.execute("delete from decisions")
    for (category, version), rows in grouped.items():
        thresholds = []
        for threshold in (0.5, 1, 2, 3, 5, 8):
            labeled = {
                url: truth[url, category]
                for url, _, m, _ in rows
                if m >= threshold
                and (url, category) in truth
                and truth[url, category]["split"] == "calibration"
            }
            if (
                len(labeled) >= 25
                and sum(a["conflict"] for a in labeled.values()) / len(labeled) >= 0.98
            ):
                thresholds.append(threshold)
        limit = min(thresholds, default=float("inf"))
        validation = {
            url: truth[url, category]
            for url, _, m, _ in rows
            if m >= limit
            and (url, category) in truth
            and truth[url, category]["split"] == "validation"
        }
        enabled = (
            len(validation) >= 25
            and sum(a["conflict"] for a in validation.values()) / len(validation) >= 0.98
        )
        for url, title, margin, _ in rows:
            action = "exclude" if enabled and margin >= limit else "review"
            db.execute(
                "insert or replace into decisions values(?,?,?,?,?)",
                (url, title, category, action, version),
            )
    return db.execute("select decision,count(*) from decisions group by decision").fetchall()


def audit(args):
    if args.cuda:
        import torch

        assert torch.cuda.is_available()
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model = MODEL / "onnx/model_quantized.onnx"
    version = hashlib.sha256(model.read_bytes() + repr(LABELS).encode()).hexdigest()
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(77)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.cuda else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(model), options, providers=providers)
    if args.cuda and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA unavailable")
    print(session.get_providers(), flush=True)
    (ROOT / "image-cache").mkdir(exist_ok=True)
    with (
        sqlite3.connect(DB) as db,
        httpx.Client(timeout=10) as client,
        ThreadPoolExecutor(4) as pool,
    ):
        db.executescript("""CREATE TABLE IF NOT EXISTS audit(url TEXT,title TEXT,version TEXT,digest TEXT,label TEXT,margin REAL,similarity REAL, PRIMARY KEY(url,title));
        CREATE TABLE IF NOT EXISTS decisions(url TEXT,title TEXT,category TEXT,decision TEXT,version TEXT,PRIMARY KEY(url,title,category));""")
        todo = {}
        for p in candidates(args.paths, args.scan):
            url = (p.get("images") or [{}])[0].get("large") or ""
            title = p.get("title") or ""
            if not url.startswith(HOST) or not title:
                continue
            if db.execute(
                "SELECT 1 FROM audit WHERE url=? AND title=? AND version=?", (url, title, version)
            ).fetchone():
                continue
            todo[url, title] = None
            if len(todo) >= args.limit:
                break
        keys = list(todo)
        cached = {}
        for url, _ in keys:
            row = db.execute("select digest from audit where url=? limit 1", (url,)).fetchone()
            if row and (ROOT / "image-cache" / row[0]).is_file():
                cached[url] = row[0]
        for start in range(0, len(keys), 8):
            jobs = keys[start : start + 8]
            urls = {url for url, _ in jobs if url not in cached}
            cached.update(zip(urls, pool.map(lambda url: fetch(client, url), urls), strict=True))
            digests = [cached[url] for url, _ in jobs]
            for (url, title), digest in zip(jobs, digests, strict=True):
                if digest:
                    todo[url, title] = digest
            pending = [(url, title, d) for (url, title), d in zip(jobs, digests, strict=True) if d]
            while pending:
                unique = {d: t for _, t, d in pending}
                scores = {
                    d: (label, margin, sim)
                    for d, label, margin, sim in classify(unique, session, tok)
                }
                for url, title, d in pending:
                    if unique[d] == title:
                        db.execute(
                            "INSERT OR REPLACE INTO audit VALUES(?,?,?,?,?,?,?)",
                            (url, title, version, d, *scores[d]),
                        )
                pending = [x for x in pending if unique[x[2]] != x[1]]
            db.commit()
        print(calibrate(db, list(load(args.annotations)) if args.annotations else []))
        print(
            "attempted",
            len(todo),
            "failed",
            sum(d is None for d in todo.values()),
            "indexed",
            db.execute("SELECT count(*) FROM audit").fetchone()[0],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument(
        "--annotations", type=Path, default=Path(__file__).with_name("visual_labels.jsonl")
    )
    parser.add_argument("--cuda", action="store_true")
    audit(parser.parse_args())
