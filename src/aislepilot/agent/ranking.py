"""Reorder verified candidates. Explicit price/rating sorts bypass this stage."""

import os
import re
from functools import lru_cache
from pathlib import Path

from aislepilot.events import emit
from aislepilot.retrieval import document_vectors, infer, model_version

HINTS = {
    "通勤": "commute lightweight portable",
    "旅行": "travel compact",
    "录歌": "vocals studio recording",
    "直播": "streaming podcast",
    "游戏": "gaming",
    "轻便": "lightweight",
    "降噪": "noise cancelling",
    "敏感": "sensitive skin",
    "自学": "beginner",
    "运动": "sport running",
    "便携": "portable compact",
}


@lru_cache(maxsize=256)
def query_vector(path, version, query):
    return infer(path, [query])[0]


def reorder(products, goal, preference, mode=None):
    if len(products) < 2 or goal.sort != "relevance":
        return products
    mode = mode or os.getenv("PILOT_RERANK", "lexical")
    soft = [c for c in goal.conditions if c.kind in ("use", "prefer", "environment")]

    def terms(c):
        return " ".join([c.value, *[v for k, v in HINTS.items() if k in c.quote]])

    docs = tuple(" ".join([p.title, *p.features])[:512] for p in products)
    scores = []
    for p, d in zip(products, docs, strict=True):
        words = set(re.findall(r"\w+", d.lower()))
        score = preference(p)
        for c in soft:
            tokens = set(re.findall(r"[a-z]+", terms(c).lower()))
            score += len(tokens & words) / max(1, len(tokens)) / c.priority
        scores.append(score)
    if mode in ("dense", "hybrid") and soft:
        dense = os.getenv("PILOT_EMBEDDING_DIR")
        cross = os.getenv("PILOT_CROSS_ENCODER_DIR")
        query = goal.category + " " + " ".join(terms(c) for c in soft)
        if dense and Path(dense).is_dir():
            version = model_version(dense)
            vecs = document_vectors(dense, version, docs)
            similarities = vecs @ query_vector(dense, version, query)
            scores = [s + float(v) for s, v in zip(scores, similarities, strict=True)]
        if mode == "hybrid" and cross and Path(cross).is_dir():
            import math

            values = infer(cross, [(query, d) for d in docs])
            for i, v in enumerate(values):
                scores[i] += 1 / (1 + math.exp(-max(-40, min(40, float(v[-1])))))
    order = sorted(range(len(products)), key=lambda i: scores[i], reverse=True)
    emit(
        "rerank",
        mode=mode,
        items=[dict(id=products[i].product_id, score=round(scores[i], 4)) for i in order],
    )
    return [products[i] for i in order]
