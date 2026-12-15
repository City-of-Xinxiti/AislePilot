"""Offline ranking and textual entailment checks with fixed, labeled pairs."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

from aislepilot.agent.ranking import reorder
from aislepilot.catalog_quality import ROOT
from aislepilot.memory.store import Constraint, ShoppingGoal
from aislepilot.retrieval import infer
from aislepilot.schemas.catalog import Product

# Equal input ranks, both input orders tested. Kept separate from training.
RANK = [
    (
        "headphones",
        "commute",
        "通勤",
        "Compact travel earbuds in a pocket case",
        "Studio monitoring DJ earphones with long cable",
    ),
    (
        "microphone",
        "gaming",
        "游戏",
        "Desktop microphone for team voice chat and gaming",
        "Classical instrument microphone",
    ),
    (
        "microphone",
        "recording",
        "录歌",
        "Vocal studio recording microphone for singers",
        "Outdoor field interview microphone",
    ),
    (
        "coffee maker",
        "portable",
        "旅行",
        "Compact portable camping coffee brewer",
        "Large countertop machine twelve cups",
    ),
    (
        "guitar",
        "beginner",
        "自学",
        "Entry level student guitar including lessons",
        "Advanced professional stage guitar",
    ),
    (
        "shampoo",
        "sensitive",
        "敏感",
        "Gentle care for delicate sensitive scalp",
        "Extra strength clarifying formula",
    ),
    (
        "cleanser",
        "sensitive skin",
        "敏感",
        "Fragrance free gentle sensitive skin wash",
        "Strongly perfumed facial scrub",
    ),
    (
        "headphones",
        "running",
        "运动",
        "Sweat resistant sports running earphones",
        "Home cinema headphones",
    ),
    (
        "makeup brush",
        "travel",
        "旅行",
        "Mini folding brush with pouch",
        "Full sized vanity brush collection",
    ),
    (
        "microphone",
        "streaming",
        "直播",
        "Live broadcast and podcast desktop microphone",
        "Guitar amplifier microphone",
    ),
    (
        "ice maker",
        "portable",
        "便携",
        "Small portable ice machine with carry handle",
        "Built in commercial high capacity ice maker",
    ),
    (
        "headphones",
        "noise cancellation",
        "降噪",
        "Active noise cancelling earphones",
        "Open air headphones for awareness",
    ),
]
NLI = [
    ("This microphone has a USB connection.", "The microphone connects via USB.", 1),
    ("Does not support Bluetooth.", "It supports Bluetooth.", 0),
    ("This set includes three different tips.", "The product weighs four grams.", 2),
    ("The earbuds are water resistant.", "The product has a battery life of six hours.", 2),
    ("Compatible with iPhone and Android.", "This product works with Android phones.", 1),
    ("The unit weighs 40 grams.", "The unit weighs 400 grams.", 0),
    ("These headphones are wired only.", "These headphones work wirelessly.", 0),
    ("The cable is detachable.", "The cable can be removed.", 1),
    ("The guitar is red.", "The guitar is easy for beginners to play.", 2),
    ("The microphone uses XLR.", "The microphone includes a stand.", 2),
    ("This cleanser contains no fragrance.", "The cleanser is fragrance free.", 1),
    ("Contains alcohol.", "This product contains no alcohol.", 0),
]


def run():
    os.environ["PILOT_EMBEDDING_DIR"] = str(ROOT / "models/all-MiniLM-L6-v2")
    os.environ["PILOT_CROSS_ENCODER_DIR"] = str(ROOT / "models/ms-marco-MiniLM-L-6-v2")
    results = {}
    for mode in ["lexical", "dense", "hybrid"]:
        ok = []
        start = perf_counter()
        for category, value, quote, positive, negative in RANK:
            goal = ShoppingGoal(
                category=category, conditions=[Constraint(kind="use", value=value, quote=quote)]
            )
            products = [
                Product(
                    product_id=str(i), title=title, source=dict(dataset="example", record_id=str(i))
                )
                for i, title in enumerate((positive, negative))
            ]
            winners = [
                reorder(order, goal, lambda p: 0, mode)[0].product_id
                for order in (products, products[::-1])
            ]
            ok.append(winners == ["0", "0"])
        results[mode] = dict(
            dev=sum(ok[:6]),
            validation=sum(ok[6:]),
            pairs=len(ok),
            ms=round((perf_counter() - start) * 1000),
        )
    logits = infer(str(ROOT / "models/nli-deberta-v3-xsmall"), [(a, b) for a, b, _ in NLI])
    results["nli"] = dict(
        correct=sum(int(logit.argmax()) == row[2] for row, logit in zip(NLI, logits, strict=True)),
        pairs=len(NLI),
    )
    return results


if __name__ == "__main__":
    result = run()
    print(result)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2), encoding="utf8")
