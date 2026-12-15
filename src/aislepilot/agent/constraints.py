"""Ground condition changes in user quotes before constructing Rank queries."""

import re

from aislepilot.agent.headphones import WEAR, headband_change, normalize_fit, search_terms
from aislepilot.agent.semantics import ALIASES, canonical, reconcile
from aislepilot.memory.store import Constraint

ATTRS = {
    "wireless": "无线",
    "bluetooth": "蓝牙",
    "portable": "便携",
    "noise cancelling": "降噪",
    "waterproof": "防水",
    "black": "黑色",
    "red": "红色",
    "white": "白色",
    "adjustable": "可调节",
    "stainless steel": "不锈钢",
    "fragrance free": "无香",
    "alcohol free": "无酒精",
    "usb": "USB",
    "xlr": "卡农",
}
RANK = set(ATTRS) - {"fragrance free", "alcohol free", "usb", "xlr"}
ATTR_KEYS = {cn.casefold(): key for key, cn in ATTRS.items()}
CATEGORIES = {
    "microphone stand": "麦克风支架",
    "microphone accessory": "麦克风配件",
    "guitar strings": "吉他弦",
    "guitar stand": "吉他支架",
    "guitar picks": "吉他拨片",
    "guitar accessory": "吉他配件",
    "coffee filter": "咖啡滤纸",
    "coffee maker carrying case": "咖啡机(?:收纳包|便携包|保护套)",
    "ice maker cleaner": "制冰机清洁剂",
    "makeup brush cleaner": "化妆刷(?:清洗垫|清洁垫|清洁剂|清洗器)",
    "makeup brush holder": "化妆刷(?:收纳架|晾晒架|架|收纳盒)",
    "shampoo brush": "洗发刷|洗头刷|头皮按摩刷",
    "coffee maker": "咖啡机",
    "microphone": "麦克风|话筒",
    "guitar": "吉他",
    "headphones": "耳机|耳麦",
    "ice maker": "制冰机",
    "cleanser": "洗面奶|洁面",
    "shampoo": "洗发水",
    "conditioner": "护发素",
    "perfume": "香水",
    "makeup brush": "化妆刷",
    "lipstick": "口红",
    "drum": "架子鼓",
}


def category(text):
    text = re.sub(r"\bmics?\b", "microphone", text.lower())
    if re.search(
        r"(?:带|含|内置|配有).{0,8}(?:麦克风|话筒|麦).{0,6}(?:耳机|耳麦)|吉他[^，。]{0,10}的耳机|(?:耳机|耳麦).{0,4}(?:带|内置|含)麦|\b(?:headsets?|earbuds?|headphones?) with (?:a )?microphone",
        text,
    ):
        return "headphones"
    if re.search(r"\b(?:headsets?|earbuds?|earphones?)\b", text):
        return "headphones"
    return next(
        (en for en, cn in CATEGORIES.items() if re.search(cn + r"|\b" + en + r"s?\b", text)), ""
    )


_MONEY_CODE = r"(?:usd|eur|cny|gbp|jpy|hkd|rmb|dollars?|yuan|euros?|pounds?)"
_AMOUNT = r"\d+(?:[,.]\d+)*"
_PRICE_PHRASE = re.compile(
    rf"(?:\b(?:under|below|less than|up to|at most|no more than|max(?:imum)?(?: price)?|budget(?: of)?)\s*|[<≤]=?\s*)"
    rf"(?:{_MONEY_CODE}\s*|[$¥€£]\s*)?{_AMOUNT}(?:\s*{_MONEY_CODE})?\b"
    rf"|(?:\b{_MONEY_CODE}\s*|[$¥€£]\s*){_AMOUNT}\b"
    rf"|\b{_AMOUNT}\s*{_MONEY_CODE}\b",
    re.I,
)
_RATING_PHRASE = re.compile(
    rf"\b(?:rated\s+)?(?:(?:at least|above|over|minimum)\s+)?{_AMOUNT}\s*[-+]?\s*stars?"
    r"(?:\s+(?:and up|or (?:above|higher|better)))?\b",
    re.I,
)


def catalog_terms(query):
    query = re.sub(r"(?:型号|\bmodel\b)\s*[:：#]?\s*(?=[A-Za-z0-9_-]*\d)", " ", query, flags=re.I)
    query = _RATING_PHRASE.sub(" ", query)
    query = _PRICE_PHRASE.sub(" ", query)
    query = re.sub(
        r"\b(?:(?:min[_ ]?)?rating|(?:max[_ ]?)?price|budget|sort|currency)\b\s*[:=<>]*\s*(?:\d+(?:\.\d+)?|asc|desc|USD|CNY)?",
        "",
        query,
        flags=re.I,
    )
    query = re.sub(r"\bmic\b", "microphone", query, flags=re.I)
    query = re.sub(r"\s+\b(?:with|for|and|priced)\s*$", "", query, flags=re.I)
    return " ".join(query.strip(" ,;").split())


def category_only(quote):
    name = category(quote)
    if not name:
        return False
    entity = rf"(?:{CATEGORIES[name]}|{name}s?)"
    return bool(
        re.fullmatch(
            rf"(?:请|帮我|麻烦|可以|我想|想|给我|找|买|推荐|搜|看|几款|一个|一把|一款|个|一下|"
            rf"show me |find |some |a |an |please )*{entity}(?: options| please|[。！!？，,. ]|吗)*",
            quote.strip(),
            re.I,
        )
    )


def merge(goal, plan, text, turn):
    conditions = {c.value.casefold(): c for c in goal.conditions}
    for c in conditions.values():
        if c.kind == "prefer" and re.search(
            r"^(?:不喜欢|不要|不考虑|讨厌)" + re.escape(ATTRS.get(c.value, c.value)) + r"的?$",
            c.quote,
            re.I,
        ):
            c.kind = "exclude"
    previous = set(conditions)
    had_conditions = bool(conditions)
    for edit in plan.changes:
        if edit.quote not in text or category_only(edit.quote):
            continue
        key = canonical(edit.value, ATTR_KEYS)
        if key != edit.value:
            edit = edit.model_copy(update={"value": key})
        if (
            re.search(
                r"(?:rating|stars?|price|currency|budget|评分|预算|\d+分|美元|人民币)",
                key + " " + edit.quote,
                re.I,
            )
            and key not in ATTRS
        ):
            continue
        if key in CATEGORIES or key == category(text):
            continue
        if edit.kind in ("require", "exclude"):
            # A description of the room or device informs the comparison.
            start = text.index(edit.quote)
            context = re.split(r"[，,。！!?？]", text[:start])[-1] + edit.quote
            explicit = re.search(
                r"必须|一定要|只要|不能|不要|不喜欢|不想买|不考虑|讨厌|戴不了|拒绝|排除|不接受|不带|不含|禁止|不想要|"
                r"\b(?:must|require|need|exclude|without|avoid|no|only)\b",
                context,
                re.I,
            )
            if not explicit and key not in ATTRS:
                if re.search(
                    r"响|吵|噪|环境|房间|空间|桌面|设备|电脑|手机|键盘|noisy|loud|room|desk|computer",
                    edit.quote,
                    re.I,
                ):
                    edit = edit.model_copy(update={"kind": "environment"})
        resolving = key in goal.conflicts and re.fullmatch(
            r"(?:必须有|必须|一定要|要排除|排除|不要)[。！ ]*", text
        )
        if resolving:
            goal.conflicts.remove(key)
        if not resolving and edit.kind in ("require", "exclude", "remove") and key in ATTRS:
            aliases = [key, ATTRS[key], *(a for a, target in ALIASES.items() if target == key)]
            if not any(
                re.search(
                    r"(?<![a-z])" + re.escape(a) + r"(?![a-z])" if a.isascii() else re.escape(a),
                    edit.quote,
                    re.I,
                )
                for a in aliases
            ) and not (
                edit.kind == "remove"
                and {"fragrance free": "香味", "alcohol free": "酒精"}.get(key, "__") in edit.quote
            ):
                continue
        if edit.kind == "remove":
            conditions.pop(key, None)
        else:
            conditions[key] = edit.model_copy(update={"turn": turn})
    reconcile(conditions, goal, ATTRS, text, turn)
    detected = category(text)
    if (detected or goal.category or category(plan.query)) == "headphones":
        normalize_fit(conditions, text, turn)
        for label, attr, kind in [("通勤", "commute", "use"), ("轻便", "lightweight", "prefer")]:
            if (
                label in text
                and not re.search(r"不[^，。]{0,4}" + label, text)
                and not any(label in c.quote for c in conditions.values())
            ):
                conditions[attr] = Constraint(kind=kind, value=attr, quote=label, turn=turn)
        if re.search(r"不要带麦|不带麦|不用麦克风|不需要麦克风|不用带麦", text):
            conditions.pop("built-in mic", None)
            if re.search(r"不要带麦|不带麦", text):
                conditions["built-in mic"] = Constraint(
                    kind="exclude", value="built-in mic", quote=text[:180], turn=turn
                )
        elif re.search(
            r"(?:带|含|内置|配有).{0,8}(?:麦克风|话筒|麦)|(?:耳机|耳麦).{0,4}带麦", text
        ):
            conditions["built-in mic"] = Constraint(
                kind="require", value="built-in mic", quote=text[:180], turn=turn
            )
        if re.search("入耳|耳塞|半入耳", text) and not re.search(
            "区别|为什么|怎么样|比较|对比", text
        ):
            for k in list(conditions):
                if re.fullmatch(r"in[ -]?ear(?: headphones?| earphones?)?|earbuds?|入耳式?", k):
                    del conditions[k]
            match = re.search(
                r"(不是不喜欢|不排斥|取消|不要|不喜欢|排除|不想买|不想戴|不想要|不接受|不考虑|讨厌|优先|最好)?(?:半入耳|入耳式?|耳塞)(?:的)?(?:耳机)?(也可以|不要|不喜欢)?",
                text,
            )
            prefix = match[2] or match[1]
            if prefix not in ("也可以", "不是不喜欢", "不排斥", "取消"):
                kind = (
                    "prefer" if prefix in ("优先", "最好") else "exclude" if prefix else "require"
                )
                if (
                    kind == "require"
                    and "over-ear" in conditions
                    and conditions["over-ear"].turn < turn
                    and conditions["over-ear"].kind == "require"
                ):
                    del conditions["over-ear"]
                conditions["in-ear"] = Constraint(
                    kind=kind, value="in-ear", quote=match[0], turn=turn
                )
        change = headband_change(text)
        if change:
            # Keep the chosen form in the retrieval request, separate from the base query.
            goal.query = WEAR.sub(" ", goal.query)
            goal.query = re.sub(
                r"\b(?:must|exclude|without|headband)\b", " ", goal.query, flags=re.I
            )
            if not re.search(r"入耳|耳塞|earbuds?", text, re.I):
                goal.query = re.sub(r"\b(?:earbuds?|in[- ]ear)\b", " ", goal.query, flags=re.I)
    goal.conditions = list(conditions.values())
    goal.intent = plan.action
    goal.missing_information = plan.missing if plan.action == "clarify" else ""
    goal.category = detected or goal.category or category(plan.query)
    if detected and not re.search(r"[A-Za-z]+\d|\d+[A-Za-z]+", text):
        extra = [
            a
            for a, cn in ATTRS.items()
            if (cn in text or re.search(r"\b" + a + r"\b", text, re.I))
            and a not in conditions
            and a in plan.query.lower()
            and "不要求" + cn not in text
        ]
        if not goal.query or re.fullmatch(
            r"(?:帮我|我想|想|请)?(?:搜|找|买|看看|推荐)(?:一款|几款|个|一把)?(?:"
            + CATEGORIES[detected]
            + r")(?:[，, ]*(?:预算|评分|价格|按|最多|至少|不超过|\d).*)?",
            text,
        ):
            goal.query = " ".join([detected, *extra])
    goal.query = catalog_terms(goal.query)
    for condition in goal.conditions:
        if condition.kind == "use":
            goal.query = re.sub(
                r"\s+for\s+" + re.escape(condition.value) + r"\b.*$", "", goal.query, flags=re.I
            )
    for a in ATTRS:
        if (
            a in previous - conditions.keys()
            or "不要求" + ATTRS[a] in text
            or "取消" + ATTRS[a] in text
        ):
            goal.query = re.sub(r"\b" + a + r"\b", "", goal.query, flags=re.I)
        goal.query = re.sub(
            r"\b(?:must(?: have| be)?|exclude|without) " + a + r"\b", "", goal.query, flags=re.I
        )
    goal.query = " ".join(goal.query.split()) or goal.category
    if goal.category and not category(goal.query) and not re.search(r"[a-zA-Z]+\d", goal.query):
        goal.query = goal.category + " " + goal.query
    exact = re.search(r"(?:型号|model)\s*[:：]?\s*([a-zA-Z0-9_-]*\d[a-zA-Z0-9_-]+)", text, re.I)
    if exact:
        goal.conditions = [
            c
            for c in goal.conditions
            if not re.match(r"^(?:型号|model\b)", c.quote, re.I)
            and c.value.lower() != exact[1].lower()
        ]
        if not re.search(r"\b" + re.escape(exact[1]) + r"\b", goal.query, re.I):
            goal.query = f"{goal.category or goal.query} {exact[1]}".strip()
        goal.conditions.append(
            Constraint(kind="require", quote=exact[0], value=exact[1], turn=turn)
        )
    if goal.conditions:
        goal.brief = "，".join(
            dict.fromkeys(c.quote for c in sorted(goal.conditions, key=lambda c: c.priority))
        )
    elif had_conditions:
        goal.brief = goal.category or goal.query
    elif detected:
        goal.brief = text[:500]


def query_for(goal, query=None):
    base = catalog_terms(query or goal.query) or goal.category or goal.query
    base = search_terms(base, goal)
    if goal.category == "headphones" and any(
        c.value == "built-in mic" and c.kind == "require" for c in goal.conditions
    ):
        base = re.sub(r"\b(?:with (?:a )?)?(?:microphone|mic)\b", " ", base, flags=re.I)
        if re.fullmatch(
            r"[\s]*(?:gaming\s+)?headsets?(?:\s+for gaming)?\s*", base, re.I
        ) and re.search("gaming|游戏", base + goal.brief):
            base = "gaming headset"
        if not re.search(r"\b(?:earbuds?|headsets?)\b", base, re.I):
            base = "gaming headset" if re.search("gaming|游戏", base + goal.brief) else "headset"
    if goal.category == "headphones" and any(
        c.value == "built-in mic" and c.kind == "exclude" for c in goal.conditions
    ):
        base = re.sub(r"\b(?:with (?:a )?)?(?:microphone|mic)\b", " ", base, flags=re.I)
    if goal.category == "headphones" and not re.search(
        r"headphone|headset|earphone|earbud|in.ear|open.ear|bone conduction", base, re.I
    ):
        base += " headphones"
    for c in goal.conditions:
        if c.kind == "use" and c.value.isascii() and c.value.lower() != goal.category:
            base = re.sub(r"\b(?:for )?" + re.escape(c.value) + r"\b", " ", base, flags=re.I)
        if c.kind == "exclude" and c.value.lower() not in RANK:
            base = re.sub(r"\b" + re.escape(c.value) + r"\b", " ", base, flags=re.I)
    base = base.strip() or goal.category
    for c in goal.conditions:
        attr = c.value.lower()
        if c.kind == "require" and attr in ATTRS and attr not in RANK:
            if not re.search(r"\b" + re.escape(attr) + r"\b", base, re.I):
                base += " " + attr
            continue
        if c.kind not in ("require", "exclude") or attr not in RANK:
            continue
        base = re.sub(r"\b" + attr + r"\b", "", base, flags=re.I)
        base += (" must " if c.kind == "require" else " exclude ") + attr
    return " ".join(base.split())
