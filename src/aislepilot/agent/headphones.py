"""Headphone fit, corrections, and checks against the original catalog category."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from aislepilot.catalog_quality import category_evidence, lookup
from aislepilot.memory.store import Constraint

HEADBAND = r"头戴(?:式)?|戴头上(?:的)?|包耳(?:式)?|压耳(?:式)?|\b(?:over|on|around)[- ]?ear\b|\bcircumaural\b"
BUDS = r"入耳(?:式)?|耳塞(?:式)?|半入耳|平头塞|\bin[- ]?ear\b|\bear[- ]?buds?\b|\biems?\b"
WEAR = re.compile(HEADBAND, re.I)
ALTERNATIVE = re.compile(BUDS + r"|骨传导|耳夹式|\b(?:ear[- ]?clips?|bone conduction)\b", re.I)
AUDIO = re.compile(
    r"耳机|耳麦|\b(?:headphones?|headsets?|earphones?|earbuds?|iems?|in[- ]ear monitors?)\b", re.I
)
ACCESSORY = re.compile(
    r"\b(?:replacement (?:ear|head)|ear ?pads?|ear ?tips?|ear cushions?|carrying case|case for|headphone (?:stand|holder|adapter|cable|amplifier))\b|替换耳罩|耳机支架",
    re.I,
)
REJECT = re.compile(
    r"(?:不(?:太|怎么)?喜欢|不想(?:要|戴|买)?|不要|拒绝|排除|不考虑|不接受|讨厌|别(?:给我)?推荐|别要|avoid|exclude|(?:don't|do not) (?:want|like)|no )\s*(?:那种|这种|戴|用|买)?\s*(?:"
    + HEADBAND
    + r")",
    re.I,
)
REJECT_AFTER = re.compile(
    r"(?:"
    + HEADBAND
    + r")(?:的)?(?:耳机)?(?:我)?(?:不(?:太)?喜欢|不想要|不接受|不考虑|不要|戴不了)",
    re.I,
)
ALLOW = re.compile(
    r"(?:可以接受|(?<!不)接受|取消排除|不排斥|不排除|不介意|不用排除|不是不喜欢)\s*(?:"
    + HEADBAND
    + r")|(?:"
    + HEADBAND
    + r")(?:的)?(?:也|都)?(?:可以|能接受|行|没问题|不限)",
    re.I,
)
REQUIRE = re.compile(r"(?:只要|就要|必须(?:是)?|改成|改买|换成)\s*(?:" + HEADBAND + r")", re.I)


def headband_change(text):
    # An explicit reversal wins over a negative phrase contained in it.
    edits = [
        (m.end(), kind, m[0])
        for pattern, kind in (
            (ALLOW, "remove"),
            (REQUIRE, "require"),
            (REJECT, "exclude"),
            (REJECT_AFTER, "exclude"),
        )
        for m in pattern.finditer(text)
    ]
    return max(edits, key=lambda e: e[0])[1:] if edits else None


def normalize_fit(conditions, text, turn):
    change = headband_change(text)
    for key, condition in list(conditions.items()):
        if not (WEAR.search(key) or key in ("headband", "headband headphones")):
            continue
        if change:
            del conditions[key]
        elif condition.kind == "prefer" and REJECT.search(condition.quote):
            del conditions[key]
            conditions["over-ear"] = condition.model_copy(
                update={"value": "over-ear", "kind": "exclude"}
            )
    if change:
        kind, quote = change
        if kind == "require":
            for key, c in list(conditions.items()):
                if ALTERNATIVE.search(key) and c.kind == "require" and c.turn < turn:
                    del conditions[key]
        if kind != "remove":
            conditions["over-ear"] = Constraint(kind=kind, value="over-ear", quote=quote, turn=turn)
        # A model suggestion of earbuds is not a second customer requirement.
        for key, c in list(conditions.items()):
            if ALTERNATIVE.search(key) and c.turn == turn and not ALTERNATIVE.search(text):
                del conditions[key]


def fit(goal):
    return next((c.kind for c in goal.conditions if c.value == "over-ear"), None)


def search_terms(query, goal):
    if goal.category != "headphones":
        return query
    choice = fit(goal)
    buds = next((c.kind for c in goal.conditions if c.value == "in-ear"), None)
    if buds == "require" or choice == "exclude":
        query = re.sub(
            r"\b(?:commut(?:er|ing|e)|portable|light[- ]?weight|for commuting)\b",
            " ",
            query,
            flags=re.I,
        )
        query = re.sub(r"\bfor\s*$", "", query, flags=re.I)
    if buds == "exclude":
        query = re.sub(BUDS, " ", query, flags=re.I)
        if choice == "exclude":
            return " ".join((WEAR.sub(" ", query) + " open-ear").split())
    if buds == "require" and choice != "require":
        query = WEAR.sub(" ", query)
        query = re.sub(BUDS, " ", query, flags=re.I) + " earbuds"
    if choice == "require" and not WEAR.search(query):
        return query + " over-ear"
    if choice != "exclude":
        return query
    query = re.sub(r"\bheadband\b", " ", query, flags=re.I)
    query = WEAR.sub(" ", query)
    if (
        buds != "exclude"
        and not ALTERNATIVE.search(query)
        and not re.search("open[- ]ear|ear[- ]hook", query, re.I)
    ):
        query += " earbuds"
    return " ".join(query.split())


def fit_signs(text):
    return bool(WEAR.search(text)), bool(ALTERNATIVE.search(text))


def title_key(title):
    # Some catalog variants append a driver size to the same model and color.
    title = re.sub(r",\s*\d+(?:\.\d+)?\s*mm\s+drivers?$", "", title, flags=re.I)
    title = re.sub(
        r"\s*[\(（\[]\s*(?:red|blue|black|white|silver|pink|grey|green)\s*[\)）\]]$",
        "",
        title,
        flags=re.I,
    )
    return " ".join(re.findall(r"\w+", title.casefold()))


_index_lock = Lock()


@lru_cache(maxsize=2)
def _category_index(path, mtime):
    categories = {}
    with path.open("rb") as file:
        for line_number, line in enumerate(file, 1):
            lower = line.lower()
            if not any(
                term in lower
                for term in (b"headphon", b"headset", b"earphon", b"earbud", b"in-ear", b"in ear")
            ):
                continue
            data = json.loads(line)
            leaf = category_evidence(data)
            if leaf:
                categories[(str(line_number), data.get("parent_asin"))] = leaf
    return categories


def catalog_match(product):
    subject = re.split(r"\b(?:with|includes?)\b", product.title, maxsplit=1, flags=re.I)[0]
    if re.search(
        r"\b(?:splitters?|adapters?|extension cord|extension cable|converters?|dacs?|amplifiers?|mixers?|headphone jack|volume controller|microphone headset|headset microphone)\b",
        subject,
        re.I,
    ):
        return False
    if re.search(
        r"\b(?:replacement|replace(?:ment)? for|spare parts?|ear ?pads?|headbands? for|covers? for|cables? for|microphone for|mic for|boom mic for|adapter for|charging case|cleaning kit|travel bag)\b",
        subject,
        re.I,
    ):
        return False
    if re.search(
        r"\b(?:mic(?:rophone)?|cable|adapter|stand|case|holder|tips?)\b.*\bfor\b.*\b(?:headphones?|earbuds?|headsets?)\b",
        subject,
        re.I,
    ):
        return False
    if not AUDIO.search(product.title) or ACCESSORY.search(product.title):
        return False

    indexed, image = lookup(product)
    if image in ("guitar", "violin"):
        return False
    if (
        indexed
        and re.search("DJ Headphones|Over.Ear|On.Ear", indexed, re.I)
        and re.search(BUDS, product.title, re.I)
    ):
        return False
    if indexed == "":
        return True
    if indexed:
        return bool(AUDIO.search(indexed) or ALTERNATIVE.search(indexed))
    source = product.source
    if source.dataset != "meta_Musical_Instruments.jsonl":
        return True
    root = Path(
        os.getenv(
            "PILOT_METADATA_DIR",
            Path(__file__).resolve().parents[4] / "data/raw/amazon_reviews_2023/metadata",
        )
    )
    file = root / source.dataset
    if not file.is_file():
        return True
    with _index_lock:
        index = _category_index(file, file.stat().st_mtime_ns)
    leaf = index.get((source.record_id, product.product_id))
    if (
        leaf
        and re.search("DJ Headphones|Over.Ear|On.Ear", leaf, re.I)
        and re.search(BUDS, product.title, re.I)
    ):
        return False
    return not leaf or bool(AUDIO.search(leaf) or ALTERNATIVE.search(leaf))
