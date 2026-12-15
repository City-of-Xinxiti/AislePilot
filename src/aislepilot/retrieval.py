"""Rank source-bound snippets with lexical, optional dense and pair scoring."""

import os
import re
from functools import lru_cache
from pathlib import Path

from aislepilot.verification import chunks


@lru_cache(maxsize=2)
def encoder(path, version):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(path)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(root / "onnx/model_quantized.onnx"), options)
    return tokenizer, session


def model_version(path):
    if not path:
        return None
    return tuple(
        (Path(path) / file).stat().st_mtime_ns
        for file in ("tokenizer.json", "onnx/model_quantized.onnx")
    )


def infer(path, texts):
    import numpy as np

    tokenizer, session = encoder(path, model_version(path))
    tokens = tokenizer.encode_batch(texts)
    feed = {
        k: np.asarray([getattr(t, v) for t in tokens], dtype=np.int64)
        for k, v in [
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ]
    }
    values = session.run(None, {i.name: feed[i.name] for i in session.get_inputs()})[0]
    if values.ndim == 3:
        mask = feed["attention_mask"][:, :, None]
        pooled = (values * mask).sum(axis=1)
        return pooled / np.maximum(1e-8, np.linalg.norm(pooled, axis=1, keepdims=True))
    return values


@lru_cache(maxsize=256)
def document_vectors(path, version, texts):
    return infer(path, list(texts))


def relevant_preferences(texts, query, limit=5):
    path = os.getenv("PILOT_EMBEDDING_DIR")
    if len(texts) <= limit or not path:
        return texts[-limit:]
    vectors = infer(path, [query, *texts])
    scores = vectors[1:] @ vectors[0]
    order = sorted(range(len(texts)), key=lambda i: (float(scores[i]), i), reverse=True)
    return [texts[i] for i in sorted(order[:limit])]


def retrieve(p, query, limit=5):
    dense = os.getenv("PILOT_EMBEDDING_DIR")
    cross = os.getenv("PILOT_CROSS_ENCODER_DIR")
    return rank_chunks(
        tuple(chunks(p))[:64],
        query,
        limit,
        dense,
        cross,
        model_version(dense),
        model_version(cross),
    )


@lru_cache(maxsize=128)
def rank_chunks(records, query, limit, dense, cross, dense_version, cross_version):
    sources = list(records)
    terms = set(re.findall(r"\w+", query.casefold()))

    def overlap(s):
        return len(terms.intersection(re.findall(r"\w+", s.text.casefold())))

    if dense and sources:
        vectors = document_vectors(dense, dense_version, tuple(s.text for s in sources))
        score = vectors @ infer(dense, [query])[0]
        sources = [
            sources[i]
            for i in sorted(
                range(len(sources)),
                key=lambda i: float(score[i]) + 0.05 * overlap(sources[i]),
                reverse=True,
            )
        ]
    else:
        sources.sort(key=overlap, reverse=True)
    sources = sources[:16]
    if cross and sources:
        scores = infer(cross, [(query, s.text) for s in sources])
        sources = [
            sources[i]
            for i in sorted(range(len(sources)), key=lambda i: float(scores[i, -1]), reverse=True)
        ]
    return tuple(sources[:limit])
