"""Resolve unambiguous shopping edits and choose a single useful clarification."""

import math
import re

from aislepilot.agent.constraints import ATTRS, CATEGORIES, category
from aislepilot.agent.decision import CURRENCIES, CURRENCY, Decision
from aislepilot.verification import verify

PRODUCT = "|".join(CATEGORIES.values())
PURCHASE = re.compile(
    r"想买|想换|想挑|想入手|怎么[挑选]|咋挑|新手|第一次|刚开始|初学|想整|想给|添台|想放|想喷|选购|怎么选|想选"
)
SEARCH = re.compile(r"帮我找|给我看|搜一下|直接|列出|找几|有哪几|^找|帮我搜|show me|\bfind\b", re.I)


def first_question(text, state):
    """Keep explicit usage and frequency in the shopper's words."""
    name = category(text)
    if not name or not acquisition(text, state) or len(text) > 96:
        return None
    if re.search(
        r"\d|[A-Za-z]|一定|只要|最好|不|偏好|优先|推荐几|比较|块|元|支持|需要|适配|哪个", text
    ):
        return None
    clauses = [s.strip() for s in re.split(r"[，,。！？!?、]", text) if s.strip()]
    if not clauses or not re.fullmatch(
        rf"(?:我)?(?:想买|想挑|想换|想入手)(?:一个|一套|一把|一副|个|款|支|一支)?(?:{CATEGORIES[name]})",
        clauses[0],
    ):
        return None
    changes = []
    for part in clauses[1:]:
        usage = re.fullmatch(
            r"(平时|主要|经常|偶尔|有时候|有时)?(?:用来|用于)?(打游戏|游戏|录歌|开会|直播|通勤|运动|跑步|听歌|上课|练习|录音|唱歌|出差|健身|办公|网课)",
            part,
        )
        if not usage:
            return None
        changes.append(
            dict(
                kind="use",
                value=usage[2],
                quote=part,
                priority=2 if usage[1] in ("偶尔", "有时候", "有时") else 1,
            )
        )
    return Decision(action="clarify", query=name, brief=text, changes=changes)


def direct(text, state):
    """Parse only complete clauses. Leave mixed requests to the model."""
    s = text.strip(" 。！!?？").replace(" ", "")
    old = state.goal
    name = category(text)
    query = name or old.query

    def make(action="search_products", **kw):
        return Decision(
            action=action,
            query=query,
            brief=text[:400],
            new_topic=bool(
                name and old.category and old.category != name and action == "search_products"
            ),
            **kw,
        )

    if query and re.fullmatch(
        rf"(?:(?:帮我找|搜一下|给我列出|找|推荐几款|我想看看)(?:{PRODUCT})[，,]?)?(?:不是不喜欢|我不是不喜欢|撤销|取消|去掉|不用考虑|不要求|不考虑|别给我推荐|讨厌|不要|必须)(?:{'|'.join(ATTRS.values())})(?:限制)?(?:[，,]预算改成\d+(?:{CURRENCY}))?",
        s,
    ):
        return make()
    money_only = re.fullmatch(
        rf"(?:帮我)?(?:找|搜)?(?:个|一款)?(?:{PRODUCT})?[，,]?预算(?:改为|改成)?\d+(?:\.\d+)?[千万]?(?:到\d+(?:\.\d+)?)?(?:{CURRENCY})",
        s,
        re.I,
    )
    if money_only and query:
        return make()
    if old.query:
        if re.fullmatch(
            r"(?:第[一二三四五六七八九十0-9]+(?:件|款|个|支|台|把)|头一个)(?:怎么样|有啥特点|有哪些特点|有什么需要注意的|有什么特点|适合我吗|呢|的详情)?",
            s,
        ):
            return make("get_product", indices=[1] if s.startswith("头") else [])
        if old.budget_mode == "offer" and s in ("可以", "好", "行", "先按用途看看", "同意"):
            return make("browse_by_use")
        if old.max_price is not None and (
            m := re.fullmatch(rf"({CURRENCY})(?:吧|哈|啊)?", s, re.I)
        ):
            return make(currency=CURRENCIES[m[1].upper()])
        if s in ("换一批", "换几款", "看看别的", "还有别的吗"):
            return make(different_products=True)
        if m := re.fullmatch(
            r"(?:(?:取消|去掉|清除)预算(?:限制)?|预算(?:限制)?(?:取消|不限)了?)"
            r"(?:[，,]?(?:给我看商品|(按评分从高到低|按评分排序|评分从高到低)))?",
            s,
        ):
            return make(clear_budget=True, sort="rating_desc" if m[1] else None)
        if (
            re.fullmatch(
                r"(评分不限了?|取消评分限制|不限制评分|取消评分)?[，,]?(按评分从高到低|评分从高到低|按评分排序)?",
                s,
            )
            and "评分" in s
        ):
            return make(
                clear_rating=bool(re.search("不限|取消|不限制", s)),
                sort="rating_desc" if "按" in s or "高到低" in s else None,
            )
        if m := re.fullmatch(
            r"(?:太高了[，,])?(?:评分(?:门槛)?)?(?:改为|改成|至少|不低于|调到)(?:至少)?([1-5](?:\.[0-9])?)分(?:以上)?(?:[，,]按评分从高到低)?",
            s,
        ):
            if float(m[1]) <= 5:
                return make(min_rating=float(m[1]), sort="rating_desc" if "高到低" in s else None)
        if m := re.fullmatch(
            rf"(?:把)?预算(?:改成|改为|调整到|调到|改到|提高到|降到)(\d+(?:\.\d+)?)({CURRENCY})?",
            s,
            re.I,
        ):
            return make(max_price=float(m[1]), currency=CURRENCIES.get((m[2] or "").upper()))
        if re.search("限制取消|取消限制|不要求|不用考虑|去掉|撤销", s):
            edits = [
                dict(kind="remove", quote=text[:180], value=c.value)
                for c in old.conditions
                if c.kind in ("require", "exclude", "prefer")
                and (
                    c.value.lower() in text.lower()
                    or any(
                        w in text
                        for w in (
                            ATTRS.get(c.value, "__"),
                            {"fragrance free": "香味", "alcohol free": "酒精"}.get(c.value, "__"),
                        )
                    )
                )
            ]
            if (
                edits
                and not re.search("但是|同时|改成|还要|并且|换成|另外", s)
                and len(s) < 40
                and not re.search(r"必须|不要|预算|评分|\d", s)
                and not name
            ):
                return make(changes=edits)
    if not name:
        return None
    request = (
        rf"(?:帮我|请|给我)?(?:找|看|看看|搜一下|搜|推荐)(?:几款|几个|一款|一个)?(?:{PRODUCT})"
    )
    shopping = (
        r"(?:我)?(?:能不能|请|帮我|给我|想|打算)?"
        r"(?:搜搜?|搜索|推荐|买|购买|选购|挑选?|找找?|列出?|看看?)"
        r"(?:一下)?(?:几款|几个|一款|一个|几件|一件)?"
    )
    if limit := re.fullmatch(
        rf"{shopping}(?:{PRODUCT})[，,]?最多(\d+(?:\.\d+)?)({CURRENCY})(?:吧|吗)?", s, re.I
    ):
        return make(max_price=float(limit[1]), currency=CURRENCIES[limit[2].upper()])
    if re.fullmatch(
        rf"{request}(?:吧|吗)?",
        s,
    ) or re.fullmatch(
        rf"(?:show me|please show|list|suggest) (?:some )?{re.escape(name)}(?: options)?",
        text,
        re.I,
    ):
        return make()
    if re.fullmatch(rf"(?:换个话题[，,])?(?:帮我)?(?:找|搜)(?:{PRODUCT})(?:[，,]价格不限)?", s):
        return make(clear_budget="不限" in s)
    if m := re.fullmatch(
        rf"(?:帮我)?(?:搜一下|找)(?:评分至少([1-5](?:\.\d+)?)分的(?:{PRODUCT})|(?:{PRODUCT})[，,]评分至少([1-5](?:\.\d+)?)分)",
        s,
    ):
        rating = float(m[1] or m[2])
        if rating <= 5:
            return make(min_rating=rating)
    if re.fullmatch(
        rf"(?:给我|帮我|想)?(?:找|看看|搜一下)(?:{PRODUCT})吧?[，,]?(?:预算(?:就)?|最多花|不超过)\d+(?:\.\d+)?(?:{CURRENCY})?吧?|找\d+(?:\.\d+)?(?:{CURRENCY})以内的(?:{PRODUCT})",
        s,
        re.I,
    ):
        money = re.search(rf"(\d+(?:\.\d+)?)({CURRENCY})?", s, re.I)
        return make(max_price=float(money[1]), currency=CURRENCIES.get((money[2] or "").upper()))
    if (
        re.fullmatch(
            rf"(?:找|搜一下)(?:{PRODUCT})[，,]?(?:必须|不要|支持|排除)(?:{'|'.join(ATTRS.values())})",
            s,
        )
        and "支持" not in s
    ):
        return make()
    if re.fullmatch(
        rf"(?:find|show me|list) {re.escape(name)},? (?:must(?: have| be)?|exclude|without) (?:{'|'.join(ATTRS)})",
        text,
        re.I,
    ):
        return make()
    return None


def acquisition(text, state):
    return (
        not state.turn
        and PURCHASE.search(text)
        and not SEARCH.search(text)
        and not re.search(
            r"预算|必须|不要|型号|评分|以内|美元|人民币|步骤|教程|如何安装|怎么换|怎么装", text
        )
    )


# Each dimension describes a choice whose answer changes the shortlist.
DIMENSIONS = {
    "guitar": [
        (
            "practice_volume",
            r"安静|宿舍|扰民|隔音|耳机|静音|音量",
            "练习音量会影响琴种。问练习时能否正常外放，还是要戴耳机。",
        ),
        (
            "instrument",
            r"民谣|古典|电吉他|木吉他",
            "需要安静时可考虑电吉他配耳机练习设备，琴弦仍有机械声。问更想要木吉他的弹唱音色还是电吉他的效果。",
        ),
        (
            "body_size",
            r"手小|身高|尺寸",
            "琴体大小影响抱琴姿势，弦距影响按弦力度。问抱琴和按弦哪个更容易累。",
        ),
    ],
    "guitar strings": [
        (
            "instrument",
            r"民谣|古典|电吉他|尼龙",
            "先讲民谣吉他常用钢弦、古典吉他常用尼龙弦，再问是民谣、古典还是电吉他。",
        ),
        (
            "gauge",
            r"粗细|规格|\d+",
            "同一琴种优先匹配原来的弦径，粗细会影响按弦手感。问原来的粗细是否合手。",
        ),
    ],
    "cleanser": [
        (
            "makeup",
            r"防晒|化妆|卸妆|彩妆",
            "温和度结合成分和使用感说明。问日常要洗掉防晒和彩妆，还是普通清洁。",
        ),
        ("skin_feel", r"紧绷|干燥|出油", "问现有产品洗完后有没有紧绷感，用来判断清洁强度。"),
    ],
    "coffee maker": [
        (
            "drink",
            r"美式|拿铁|黑咖啡|奶咖|浓缩|奶泡",
            "饮品类型决定是否需要奶泡功能。问常喝黑咖啡还是奶咖。",
        ),
        ("capacity", r"几杯|[一二两三四五六七八九十0-9]杯", "问高峰时连续做几杯，用来判断容量。"),
    ],
    "headphones": [
        ("fit", r"入耳|耳塞|头戴|挂耳", "佩戴结构决定耳道和耳廓的受力位置。问能否接受入耳式。")
    ],
    "drum": [
        (
            "impact",
            r"楼下|踏板|振动",
            "鼓垫和踏板的振动会沿地板传递。问主要顾虑房间内的音量还是楼下听到的振动。",
        )
    ],
}


def dimension(state, text):
    context = " ".join([text, *[m.content or "" for m in state.messages if m.role == "user"]])
    for key, answered, guide in DIMENSIONS.get(state.goal.category, []):
        if key not in state.asked and not re.search(answered, context):
            return key, guide
    return "", ""


def focus(state, strategy, sample=None):
    if strategy == "model":
        return ""
    known = {c.value.lower() for c in state.goal.conditions}
    if (
        state.goal.category == "microphone"
        and "device" not in state.asked
        and not re.search(
            "电脑|主机|手机|平板|设备|声卡|usb|xlr|pc|mac|游戏机|相机", state.goal.brief, re.I
        )
    ):
        return "device"
    options = {
        "microphone": ["usb", "xlr", "wireless"],
        "headphones": ["bluetooth", "wireless", "noise cancelling"],
        "coffee maker": ["portable", "stainless steel"],
        "ice maker": ["portable", "stainless steel"],
    }
    attrs = [
        a for a in options.get(state.goal.category, []) if a not in known and a not in state.asked
    ]
    if not attrs:
        return ""
    products = sample or state.products
    if strategy in ("gain", "hybrid") and products:

        def gain(a):
            signs = [verify(p, a).status for p in products]
            weights = [signs.count(v) / len(signs) for v in ("supported", "unsupported")]
            known = sum(weights)
            return -sum(p * math.log2(p / known) for p in weights if p) if all(weights) else 0

        attrs.sort(key=gain, reverse=True)
    return attrs[0]


def guided_choice(state, text):
    """Use a known compatibility decision for a single, unresolved purchase."""
    goal = state.goal
    if state.turn != 1 or not re.search(r"[一-龥]", text) or len(text) > 72 or state.preferences:
        return None
    if any(c.kind in ("require", "exclude") for c in goal.conditions) or re.search(
        r"预算|必须|不要|不想|已有|已经有|型号|[A-Za-z]+\d|换弦步骤|安装|怎么装", text
    ):
        return None
    if goal.category == "guitar strings":
        if not re.search("民谣|古典|电吉他|尼龙|钢弦|原声|木吉他|贝斯|尤克里里", text):
            return (
                "instrument",
                "先按琴种选弦，民谣吉他通常用钢弦，古典吉他通常用尼龙弦，两种弦的张力不同。你用的是民谣、古典还是电吉他？",
            )
        if "民谣" in text and not re.search(r"粗细|弦径|手感|规格|音色|\d|材质|品牌|镀膜", text):
            return (
                "gauge",
                "给民谣吉他换弦，我会先找和原弦粗细相近的钢弦，按弦和扫弦的手感变化会小一些。你想保持原来的手感，还是希望按起来更轻松？",
            )
    if goal.category == "guitar" and not re.search(
        "民谣|古典|电吉他|原声|木吉他|耳机|音箱|尺寸|身高", text
    ):
        if re.search("悄悄|安静|怕吵|扰民|隔音|怕影响|静音", text):
            return (
                "instrument",
                "想安静练琴，可以先看实心电吉他配耳机放大器。耳机里能听到放大的琴声，房间里仍会有拨弦声。你更想练电吉他的音色，还是想要木吉他的弹唱手感？",
            )
        if "弹唱" in text and re.search("刚开始|新手|入门|初学", text):
            return (
                "practice_volume",
                "学弹唱我会先看民谣吉他，不接音箱就能给自己伴奏。你平时能直接弹出声，还是需要戴耳机安静练？",
            )
    if (
        goal.category == "cleanser"
        and re.search("敏感|温和", text)
        and not re.search("防晒|彩妆|化妆|卸妆|成分|香精|过敏|干皮|油皮", text)
    ):
        return (
            "makeup",
            "我会先看配方简单、清洁力度温和的洁面产品，再根据每天要洗掉的东西选清洁力。你通常需要洗掉防晒或彩妆，还是只做日常清洁？",
        )
    return None
