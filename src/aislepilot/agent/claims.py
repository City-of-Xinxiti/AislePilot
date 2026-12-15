"""Check claims against one cited fragment. Keep numerical units attached to values."""

import re

from aislepilot.events import emit
from aislepilot.verification import chunks

UNITS = {
    "g": r"克|grams?|g",
    "kg": r"公斤|千克|kg",
    "hr": r"小时|hours?|hrs?|h",
    "mm": r"毫米|mm",
    "cm": r"厘米|cm",
    "m": r"米|meters?|m",
    "inch": r"英寸|inches|inch",
    "mah": "mah|毫安时",
    "db": "db|分贝",
    "hz": "hz|赫兹",
    "khz": "khz|千赫兹",
    "percent": "%|％",
    "ft": "英尺|feet|ft",
    "oz": "盎司|oz",
    "min": "分钟|minutes?|mins?",
}
SPECS = [
    (r"无香|不含香精", r"fragrance[- ]free|unscented|without fragrance|no fragrance|无香"),
    (r"无酒精|不含酒精", r"alcohol[- ]free|without alcohol|no alcohol|无酒精"),
    (r"便携|方便携带", r"\bportable\b|easy to carry|便携"),
    (r"心形指向", r"\bcardioid\b|心形指向"),
    (r"硫酸盐", r"sulfa?tes?|硫酸盐"),
    (r"防腐剂", r"preservative|防腐剂"),
    (r"保湿|滋润|水润", r"moisturi|hydrat|保湿|滋润"),
    (r"干性(?:肌肤|皮肤)", r"dry skin|干性肌肤"),
    (r"可调节", r"adjustable|可调节"),
    (r"可折叠", r"fold(?:able|ing)|可折叠"),
    (r"敏感肌", r"sensitive skin|敏感肌"),
    (r"主动降噪|\bANC\b", r"active noise cancel|\banc\b|主动降噪"),
    (r"确保|完全消除|彻底隔绝|不会刺激|有害成分|有保障", r"(?!)"),
    (r"麦克风|麦克", r"microphone|\bmic\b|麦克风"),
    (r"可拆卸", r"detach|remov|可拆卸"),
    (r"可更换", r"interchange|replac|extra|sizes|可更换"),
    (r"芯片", r"\bchip(?:set)?\b|芯片"),
    (r"减少.{0,5}(?:噪声|噪音)|降噪", r"noise (?:cancel|reduction|suppression)|\banc\b|降噪"),
    (r"超轻|轻便|轻巧|轻盈|轻量|轻薄", r"light[- ]?weight|weighs? only|轻便|轻巧|轻量"),
    (r"无线", r"\bwireless(?![- ]charg)|bluetooth|无线"),
    (r"蓝牙", r"bluetooth|蓝牙"),
    (r"防水", r"waterproof|ipx[78]|防水"),
    (r"入耳式", r"in[- ]ear|earbuds?|\biem|入耳"),
    (r"有线", r"\bwired\b|有线"),
    (r"隔音", r"isolat|隔音"),
    (r"铝合金", r"alumin[iu]|铝合金"),
    (r"不锈钢", r"stainless steel|不锈钢"),
    (r"硅胶", r"silicone|硅胶"),
    (r"USB[- ]?C|Type[- ]?C", r"(?:usb|type)[- ]?c\b"),
    (r"USB|XLR|iPhone|Android|Windows|MacBook|iPad|PS[45]|Xbox", None),
]


def grounded(reason, source):
    if re.search(r"任何环境|所有环境|百分之|[%％]|入耳检测.{0,12}稳定|绝对|零延迟", reason):
        return False
    if re.search(
        "不如|优于|逊于|比不上|更丰富|更出色|更清晰|不会感到|不会觉得|保证|一定能|完全消除", reason
    ):
        return False
    if re.search(
        r"重量.{0,8}(?:高于|低于|略高|略低|更|比)|(?:比.+|相对|明显)更?[轻重]|更轻便|音质(?:表现)?(?:出色|优秀|卓越)|相比首选|高于首选|虽然[^，。]*。$",
        reason,
    ):
        return False
    for forms in UNITS.values():
        for m in re.finditer(
            r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:" + forms + r")(?![a-z])", reason, re.I
        ):
            if not re.search(
                r"(?<![\d.])" + re.escape(m[1]) + r"\s*(?:" + forms + r")(?![a-z])", source, re.I
            ):
                return False
    for clause in re.split("[，。；！？]", reason):
        if re.search("未标|没写|不确定|无法确认|没有明确|未说明|没提到", clause) and not re.search(
            "支持|具备|采用", clause
        ):
            continue
        for assertion, terms in SPECS:
            for match in re.finditer(assertion, clause, re.I):
                pattern = terms or re.escape(match[0])
                neg = r"(?:\bno |\bnot |\bwithout |\bdoes not support |\bnon[- ]|不支持|没有|不具备|不含)"
                negative = bool(re.search(neg + r"$", clause[: match.start()], re.I))
                signs = {
                    bool(re.search(neg + "$", source[: m.start()], re.I))
                    for m in re.finditer(pattern, source, re.I)
                }
                if signs != {negative}:
                    return False
    return True


def weight_comparison(products):
    rows = []
    for p in products:
        weights = set()
        evidence = None
        for part in chunks(p):
            if re.search("package|shipping|charging case|包装|充电盒", part.text, re.I):
                continue
            for m in re.finditer(
                r"(?:weigh(?:s|t)?|重量|重约?)\s*(?:of|only|is|:|约)?\s*(\d+(?:\.\d+)?)\s*(kg\b|kilograms?\b|公斤|千克|grams?\b|g\b|克|oz\b|ounces?\b|盎司)",
                part.text,
                re.I,
            ):
                scale = (
                    1000
                    if m[2].lower().startswith(("k", "公斤", "千克"))
                    else 28.349523125
                    if m[2].lower().startswith(("o", "盎司"))
                    else 1
                )
                weights.add(round(float(m[1]) * scale, 3))
                evidence = part
        measured = len(weights) == 1
        emit(
            "citation",
            product_id=p.product_id,
            source=p.source.model_dump(mode="json"),
            field=evidence.field if measured else "title",
            excerpt=evidence.text if measured else p.title,
            reason="重量" if measured else "缺少可比较的重量数据",
        )
        rows.append(
            (p.title.split(",")[0][:30].strip(), next(iter(weights)) if len(weights) == 1 else None)
        )
    if any(v is None for _, v in rows):
        return (
            "、".join(name for name, v in rows if v is None)
            + " 缺少可比较的重量数据，暂时无法判断哪款更轻。"
        )
    return "，".join(f"{name} 重 {v:g} 克" for name, v in sorted(rows, key=lambda r: r[1])) + "。"


def supported_alternative(product, goal):
    """Pick a documented design detail when a generated explanation loses its support."""
    choices = []
    if any(c.kind == "require" and c.value == "built-in mic" for c in goal.conditions):
        choices.append(
            (r"\b(?:mic|microphone)\b", "配有麦克风，可用来语音通话。选购时先核对设备接口。")
        )
    if re.search("轻便|轻巧|通勤", goal.brief):
        choices.extend(
            [
                (r"\blight[- ]?weight\b", "采用轻量设计，适合在意佩戴负担的通勤场景。"),
                (r"\bearfins?\b", "有耳翼设计，走路时能帮助固定耳机。"),
                (r"\b(?:ear tips?|eartips?)\b", "带有耳塞套，通勤时可以重点看佩戴贴合度。"),
            ]
        )
    choices.extend(
        [
            (r"\b(?:in[- ]ear|earbuds?)\b", "采用入耳式设计。"),
            (r"\bover[- ]ear\b", "采用包耳式设计。"),
        ]
    )
    for pattern, reason in choices:
        for part in chunks(product):
            if re.search(pattern, part.text, re.I) and not re.search(
                r"\b(no|without|not|non)\b", part.text, re.I
            ):
                name = re.sub(
                    r"^(?:In Ear Monitor|Gaming Headphones)\s+", "", product.title, flags=re.I
                )
                name = re.split(
                    r"[,，]|\s+(?:with|for|in.ear|earphones?|headphones?|headset|wired|\d+ drivers)\b",
                    name,
                    flags=re.I,
                )[0]
                label = " ".join(name.split()[:4]) or product.title[:22]
                return part, label + " " + reason
    return None


def claim_sources(reason, fields, primary):
    """Bind each clause to a snippet of the same item, prioritizing the original citation."""
    if primary not in fields or not grounded(reason, "\n".join(fields.values())):
        return None
    selected = {}
    for claim in re.split(r"[，。！？；\n]+", reason):
        if not claim.strip():
            continue
        match = next(
            (k for k in dict.fromkeys([primary, *fields]) if grounded(claim, fields[k])), None
        )
        if match is None:
            return None
        selected.setdefault(match, []).append(claim)
    return selected
