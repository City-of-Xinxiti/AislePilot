"""Attribute and identity checks against the exact catalog record."""

import re
from dataclasses import dataclass
from typing import Literal

from aislepilot.agent.headphones import BUDS, WEAR, fit_signs
from aislepilot.schemas.catalog import Product


@dataclass(frozen=True)
class Evidence:
    product_id: str
    dataset: str
    record_id: str
    field: str
    text: str


@dataclass(frozen=True)
class VerificationResult:
    attribute: str
    status: Literal["supported", "unsupported", "unknown", "conflict"]
    evidence: tuple[Evidence, ...]


def chunks(p: Product):
    fields = [("title", p.title)]
    for field in ("features", "description"):
        fields.extend((f"{field}.{i}", s) for i, s in enumerate(getattr(p, field)))
    for name, content in fields:
        for i, part in enumerate(re.split(r"(?<=[.!?。；;])\s+", content)):
            for offset in range(0, len(part), 240):
                yield Evidence(
                    p.product_id,
                    p.source.dataset,
                    p.source.record_id,
                    f"{name}.{i}.{offset}",
                    part[offset : offset + 280],
                )


def verify(p, attr):
    if attr == "over-ear":
        matches = [(part, fit_signs(part.text)) for part in chunks(p)]
        head = any(signs[0] for _, signs in matches)
        alt = any(signs[1] for _, signs in matches)
        state = (
            "conflict"
            if head and alt
            else "supported"
            if head
            else "unsupported"
            if alt
            else "unknown"
        )
        return VerificationResult(attr, state, tuple(part for part, signs in matches if any(signs)))
    if attr == "in-ear":
        parts = list(chunks(p))
        yes = [part for part in parts if re.search(BUDS, part.text, re.I)]
        no = [
            part
            for part in parts
            if WEAR.search(part.text)
            or re.search(r"open[- ]ear|bone conduction|耳夹", part.text, re.I)
        ]
        status = (
            "conflict" if yes and no else "supported" if yes else "unsupported" if no else "unknown"
        )
        return VerificationResult(attr, status, tuple(yes + no))
    terms = {
        "built-in mic": r"mic(?:rophone)?s?|boom mic|headsets? with mic",
        "lightweight": r"light[- ]?weight|轻便|轻巧",
        "noise cancelling": r"noise cancel(?:l?ing|lation)|anc",
        "wireless": r"wireless(?![- ]charg)|bluetooth",
        "usb": r"usb(?:[- ]?c)?",
        "fragrance free": r"fragrance[- ]free|unscented",
        "alcohol free": r"alcohol[- ]free",
    }
    expr = r"\b(?:" + terms.get(attr, re.escape(attr)) + r")\b"
    found = []
    signs = set()
    for chunk in chunks(p):
        for match in re.finditer(expr, chunk.text, re.I):
            before = chunk.text[: match.start()]
            negated = re.search(
                r"(?:\bno|\bnot|without|non|incompatible with|doesn't support|does not support|not compatible with)[ -]+(?:any |a )?$",
                before,
                re.I,
            )
            signs.add(not negated)
            found.append(chunk)
    if attr == "wireless" and re.search(r"\bwired\b", p.title, re.I):
        signs.add(False)
    if (
        attr in ("black", "red", "white")
        and not signs
        and re.search(r"\b(?:red|black|blue|white|green|silver|pink)\b", p.title, re.I)
    ):
        signs.add(False)
    status = (
        "conflict"
        if len(signs) > 1
        else "supported"
        if True in signs
        else "unsupported"
        if signs
        else "unknown"
    )
    return VerificationResult(attr, status, tuple(found))


def violations(p, goal):
    errors = []
    for c in goal.conditions:
        if c.kind not in ("require", "exclude"):
            continue
        result = verify(p, c.value.casefold())
        wanted = "supported" if c.kind == "require" else "unsupported"
        if result.status != wanted:
            errors.append(result)
    return errors


def verify_cards(cards, observations, goal, request):
    import httpx

    from aislepilot.tools.product_search import matches

    for p in cards:
        if p not in observations or violations(p, goal) or not matches(p, request, goal):
            from aislepilot.events import emit

            emit("verification_error")
            raise httpx.DecodingError("Unverified product")
