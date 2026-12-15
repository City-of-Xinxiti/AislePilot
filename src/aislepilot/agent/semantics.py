"""Resolve explicit edits in their original clause before changing a shopping goal."""

import re

from aislepilot.memory.store import Constraint

REMOVE = ("不是不喜欢", "不排除", "不要求", "取消", "不用考虑", "撤销", "去掉", "不介意", "不限")
NEGATIVE = (
    "不要",
    "不喜欢",
    "不想买",
    "不考虑",
    "讨厌",
    "别推荐",
    "别给我推荐",
    "排除",
    "must not",
    "exclude",
    "without",
)
REQUIRED = ("必须", "一定要", "只要", "must")
SOFT = ("最好", "优先", "prefer")
OPERATORS = REMOVE + NEGATIVE + REQUIRED + SOFT
ALIASES = {
    "noise cancellation": "noise cancelling",
    "anc": "noise cancelling",
    "scent free": "fragrance free",
    "cordless": "wireless",
    "bt": "bluetooth",
    "usb c": "usb-c",
    "type-c": "usb-c",
}


def canonical(value, keys):
    name = " ".join(value.casefold().split())
    return keys.get(name, ALIASES.get(name, name))


def explicit_edits(text, attributes, turn):
    names = {alias: key for key, cn in attributes.items() for alias in (key, cn)}
    names.update({alias: key for alias, key in ALIASES.items() if key in attributes})

    def options(values):
        return "|".join(
            re.escape(s) if not s.isascii() else r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])"
            for s in sorted(values, key=len, reverse=True)
        )

    names = {name.lower(): key for name, key in names.items()}
    edits = {}
    previous = {}
    continuation = re.compile(r"\s*(?:、|和|还有|及|与|或|and )\s*(" + options(names) + r")", re.I)
    conflicts = set()
    pattern = re.compile(
        r"(?P<op>"
        + options(OPERATORS)
        + r")\s*(?:支持|有|是|be |have |support )?(?P<attr>"
        + options(names)
        + r")",
        re.I,
    )
    for match in pattern.finditer(text):
        prefix = match["op"].lower()
        attrs = [(names[match["attr"].lower()], match[0])]
        end = match.end()
        while ext := continuation.match(text, end):
            end = ext.end()
            if end - match.start() > 180:
                break
            attrs.append((names[ext[1].lower()], text[match.start() : end]))
        kind = (
            "remove"
            if prefix in REMOVE
            else "exclude"
            if prefix in NEGATIVE
            else "prefer"
            if prefix in SOFT
            else "require"
        )
        for attr, quote in attrs:
            correction = re.search(
                "改成|改为|还是|说错|换成|算了", text[previous.get(attr, 0) : match.start()]
            )
            if correction or kind == "remove":
                conflicts.discard(attr)
            elif attr in edits and {kind, edits[attr].kind} == {"require", "exclude"}:
                conflicts.add(attr)
            edits[attr] = Constraint(kind=kind, value=attr, quote=quote, turn=turn)
            previous[attr] = end
    return edits, conflicts


def reconcile(conditions, goal, attributes, text, turn):
    edits, conflicts = explicit_edits(text, attributes, turn)
    outstanding = set(goal.conflicts)
    for key, edit in edits.items():
        if key in conflicts:
            outstanding.add(key)
            conditions.pop(key, None)
        else:
            outstanding.discard(key)
            if edit.kind == "remove":
                conditions.pop(key, None)
            else:
                conditions[key] = edit
    goal.conflicts = sorted(outstanding)
    for clause in re.finditer(r"(?:平时|主要|偶尔|经常)(?:用来|用于)?([^，。！？,、]{1,24})", text):
        usage = clause[1]
        if re.search("不|预算|想买|喜欢|需要|推荐|最好|必须|[0-9]", usage):
            continue
        if not any(
            c.kind == "use" and (usage in c.quote or c.quote in usage) for c in conditions.values()
        ):
            conditions[usage] = Constraint(
                value=usage,
                quote=clause[0],
                kind="use",
                turn=turn,
                priority=2 if clause[0].startswith("偶尔") else 1,
            )
