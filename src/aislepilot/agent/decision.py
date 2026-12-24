"""Shopping intent, user preferences and the next action."""

import re
from typing import Literal

from pydantic import Field

from aislepilot.agent.constraints import category, merge
from aislepilot.agent.headphones import headband_change
from aislepilot.memory.store import Constraint, SessionState, ShoppingGoal
from aislepilot.schemas.catalog import ContractModel, Currency, Price


class Decision(ContractModel):
    action: Literal[
        "clarify", "search_products", "get_product", "advise", "browse_by_use", "recommendations"
    ]
    brief: str = Field(description="当前目标，保留使用场景、设备、必须项、排除项和偏好优先级")
    query: str = Field(description="英文商品名和关键属性，延续原品类时可留空", max_length=256)
    changes: list[Constraint] = Field(default_factory=list, max_length=12)
    missing: str = ""
    hypotheses: list[str] = Field(
        default_factory=list, max_length=3, description="待确认的推断，仅用于提问"
    )
    new_topic: bool = False
    min_price: Price | None = None
    max_price: Price | None = None
    currency: Currency | None = None
    min_rating: float | None = Field(default=None, ge=1, le=5)
    sort: Literal["relevance", "price_asc", "rating_desc"] | None = None
    clear_budget: bool = False
    clear_rating: bool = False
    different_products: bool = Field(
        default=False, description="用户明确想换一批或排除刚展示的款式"
    )
    indices: list[int] = Field(default_factory=list, max_length=6)


CURRENCIES = {
    "美元": "USD",
    "美金": "USD",
    "人民币": "CNY",
    "元": "CNY",
    "块": "CNY",
    "港币": "HKD",
    "港元": "HKD",
    "欧元": "EUR",
    "英镑": "GBP",
    "日元": "JPY",
    "RMB": "CNY",
}
CURRENCIES.update({v: v for v in list(CURRENCIES.values())})
CURRENCY = "|".join(sorted(CURRENCIES, key=len, reverse=True))


MONEY = re.compile(
    r"[$€£¥￥]|美元|美金|欧元|英镑|人民币|日元|港币|港元|(?:\d|[一二三四五六七八九十百千万两])\s*(?:元|块)|"
    r"(?<![a-z])(?:USD|CNY|EUR|GBP|RMB|HKD|JPY|dollars?|euros?|pounds?|yuan)(?![a-z])",
    re.I,
)


def chinese_amount(value):
    digits = {c: i for i, c in enumerate("零一二三四五六七八九")}
    digits.update({"两": 2, "〇": 0})
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    total = section = current = 0
    for char in value:
        if char in digits:
            current = current * 10 + digits[char]
        elif char == "万":
            total += (section + current or 1) * 10000
            section = current = 0
        else:
            section += (current or 1) * units[char]
            current = 0
    if len(value) > 1 and value[-2] in "百千万" and value[-1] in digits:
        current *= units[value[-2]] // 10
    return total + section + current


def ground_numbers(plan: Decision, text: str) -> None:
    """Keep edits tied to the current turn, with separate rating and price spans."""
    number = r"\d+(?:\.\d+)?"
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    text = re.sub(
        rf"(\d+(?:\.\d+)?)\s*([千万])(?={CURRENCY}|以内|左右|到|至|$)",
        lambda m: format(float(m[1]) * (10000 if m[2] == "万" else 1000), ".12g"),
        text,
    )
    text = re.sub(
        rf"[零〇一二三四五六七八九十百千万两]+(?={CURRENCY}|以内|左右|到|至)",
        lambda m: str(chinese_amount(m[0])),
        text,
    )
    rating = re.compile(
        rf"(?:评分|星级|rating)\s*(?:至少|不低于|改成|为|at least|>=)?\s*({number})"
        rf"|({number})\s*(?:分(?!钟)|星|stars?\b)",
        re.I,
    )
    values = [float(m[1] or m[2]) for m in rating.finditer(text)]
    if values and 1 <= values[-1] <= 5 and not plan.clear_rating:
        plan.min_rating = values[-1]
    elif plan.min_rating is not None and not re.search(r"评分|星|rating|分", text, re.I):
        plan.min_rating = None
    remaining = rating.sub("", text)
    span = re.search(
        rf"(?<![\d.])({number})\s*(?:{CURRENCY})?\s*(?:到|至|[-~～])\s*({number})\s*(?={CURRENCY})",
        remaining,
        re.I,
    )
    plan.min_price = None
    if span and float(span[1]) <= float(span[2]):
        plan.min_price, plan.max_price = float(span[1]), float(span[2])
    explicit = list(
        re.finditer(
            rf"(?:预算(?:是|最多|改成|改为|调到)?|最多花|价格(?:不超过|上限|控制在)"
            rf"|最多(?=\s*{number}\s*(?:{CURRENCY})))\s*({number})(?![\d.])",
            remaining,
            re.I,
        )
    )
    if (
        not span
        and len(explicit) == 1
        and not re.search(
            r"(?:取消|撤销|不看)(?:价格|预算)|(?:到|至|[-~])\s*\d+(?:元|块|美元)?\s*(?:到|至)|[-~至]\s*\d|\d\s*到\s*\d",
            remaining,
        )
    ):
        plan.max_price = float(explicit[0][1])
    currencies = {
        CURRENCIES[m[0]]
        for m in re.finditer(r"美元|美金|欧元|日元|英镑|人民币|港元|港币|(?<=\d)[块元]", remaining)
    }
    if len(currencies) == 1:
        plan.currency = currencies.pop()
    remaining = re.sub(
        r"(?<=\d)(?:USD|CNY|EUR|GBP|HKD|JPY|RMB)|(?:USD|CNY|EUR|GBP|HKD|JPY|RMB)(?=\d)",
        " ",
        remaining,
        flags=re.I,
    )
    code = re.search(r"\d\s*(USD|EUR|CNY|RMB|GBP|HKD|JPY)(?![a-z])", text, re.I)
    if code:
        plan.currency = CURRENCIES[code[1].upper()]
    if plan.max_price is not None and plan.max_price not in [
        float(v) for v in re.findall(rf"(?<![a-zA-Z0-9.]){number}(?![\da-zA-Z.])", remaining)
    ]:
        plan.max_price = None


def update_goal(state: SessionState, plan: Decision, text: str) -> ShoppingGoal:
    ground_numbers(plan, text)
    state.turn += 1
    old = state.goal
    detected = category(text)
    if (
        old.category
        and detected
        and detected != old.category
        and re.search(r"换个话题|改买|换成|换个品类|instead", text, re.I)
    ):
        plan.new_topic = True
    if old.category == "headphones" and not detected and headband_change(text):
        plan.new_topic = False
    if old.category and detected == old.category:
        plan.new_topic = False
    if (
        not detected
        and old.query
        and (
            plan.action in ("get_product", "browse_by_use")
            or re.match(r"^(?:预算|评分|美元|人民币|不要求|不要|改成|取消|第[一二三123])", text)
        )
    ):
        plan.new_topic = False
    if (
        detected
        and old.category
        and detected != old.category
        and re.search(r"找|想买|改买|推荐|换成|^搜", text)
    ):
        plan.new_topic = True
    if plan.new_topic and plan.action != "browse_by_use":
        old = ShoppingGoal()
        state.batches.clear()
        state.edits.clear()
        state.products.clear()
        state.messages.clear()
        state.summary = ""
        state.asked.clear()
    goal = old.model_copy(deep=True)
    goal.brief = old.brief or text[:500]
    goal.query = plan.query.strip() or old.query
    if old.query and (
        re.fullmatch(r"(?:美元|人民币|欧元|日元|USD|CNY|EUR|JPY)[。！! ]*", text.strip(), re.I)
        or re.match(r"^(?:把)?(?:预算|评分|改成|取消预算|取消评分)", text.strip())
    ):
        goal.query = old.query
    if plan.clear_rating and re.search(
        r"不|取消|清除|放宽|撤销|去掉|remove|clear|any|no ", text, re.I
    ):
        goal.min_rating = None
    elif plan.min_rating is not None:
        goal.min_rating = plan.min_rating
    if plan.sort:
        goal.sort = plan.sort
    accepting_offer = (
        old.budget_mode == "offer"
        and (
            plan.action == "browse_by_use"
            or re.fullmatch(
                r"(?:可以|好啊?|行|先按用途看(?:看)?|同意|yes|ok|sure)[。！! ]*", text.strip(), re.I
            )
        )
        and (plan.max_price is None or plan.max_price == old.max_price)
        and not MONEY.search(text)
        and re.search(
            r"可以|行|好|同意|按用途|看看|先看|试试|愿意|接受|\b(?:yes|ok|sure)\b", text, re.I
        )
        and not re.search(
            r"不想|不要|不用|算了|拒绝|不同意|不愿意|不按|别|不看|不行|不可以|不接受|^不[，。！ ]?|\bno\b",
            text.strip(),
            re.I,
        )
    )
    if accepting_offer:
        plan.action = "browse_by_use"
        goal.budget_mode = "by_use"
        goal.query = old.query
        goal.brief = old.brief
    elif (
        plan.clear_budget
        and plan.action != "browse_by_use"
        and re.search(
            r"取消|不设|不限|不限制|不考虑|忽略|去掉|撤销|清除|remove|clear|no budget|any price",
            text,
            re.I,
        )
    ):
        goal.min_price = goal.max_price = goal.currency = None
        if goal.sort == "price_asc":
            goal.sort = "relevance"
    else:
        if plan.max_price is not None:
            goal.min_price = plan.min_price
            goal.max_price = plan.max_price
        if (
            (goal.max_price is not None or goal.sort == "price_asc")
            and plan.currency
            and (MONEY.search(text) or plan.currency in text.upper())
        ):
            goal.currency = plan.currency
    if (goal.min_price, goal.max_price, goal.currency) != (
        old.min_price,
        old.max_price,
        old.currency,
    ):
        goal.budget_mode = "strict"
    if (
        old.budget_mode == "offer"
        and not accepting_offer
        and (plan.action in ("advise", "browse_by_use") or re.search("不|拒绝", text))
    ):
        goal.budget_mode = "strict"
    merge(goal, plan, text, state.turn)
    goal.inferences = [h[:100] for h in plan.hypotheses] if plan.action == "clarify" else []
    if (
        goal.conditions != old.conditions
        or goal.conflicts != old.conflicts
        or (
            goal.min_price,
            goal.max_price,
            goal.currency,
            goal.min_rating,
        )
        != (old.min_price, old.max_price, old.currency, old.min_rating)
    ):
        state.edits.append(
            dict(
                turn=state.turn,
                text=text[:400],
                conditions=[c.model_dump() for c in goal.conditions],
                conflicts=goal.conflicts,
                replaced=[c.model_dump() for c in old.conditions if c not in goal.conditions],
                low=goal.min_price,
                high=goal.max_price,
                currency=goal.currency,
                rating=goal.min_rating,
            )
        )
    state.goal = goal
    return goal


def one_question(text: str) -> str:
    question = re.split(r"[?？]", text.strip(), maxsplit=1)[0].strip(" 。")
    if not question:
        return ""
    return question + ("？" if re.search(r"[\u4e00-\u9fff]", question) else "?")


POLICY = """你是购物顾问。根据当前需求、最近对话和用户最新一句决定下一步。使用用户的语言。
brief 写成完整的小结，包含买给谁、用途、优先级、明确的必须和不要、当前待解决的问题。
只更新用户实际修改的条件。不要把你的建议当成用户要求。换了商品类别才设置 new_topic。
单独的数字、设备名、是或否通常是在回答上一个问题。理解它指向什么，别再问已经回答的事。

clarify：刚表达购买意向，还有一个答案会明显改变选择时，选此动作。
设备会影响接口选择时优先确认设备。
如果已追问过，用户给了信息且品类明确，就开始找商品。预算可选，只有金额缺少币种才问币种。
search_products：明确要看商品、给出具体条件、要求换一批或回答了关键问题，就搜索。
识别要买的主体，区分附属功能。否定特征填 exclude，双重否定表示解除限制。区间预算用 min_price 和 max_price。
query 使用精简英文品类和关键特征，区分商品和配件，保留型号。用途留在 brief。
无线、蓝牙、防水、便携、降噪等明确硬条件可用 must wireless、exclude bluetooth 等，
预算和评分只用独立字段。只填用户新给的数字，其余为 null。美元 USD，人民币 CNY。
未给预算和币种时两项都留空。金额缺少币种时仍保存金额。回答上轮问题时 new_topic 为 false。
get_product：追问或比较已展示的商品，用 indices 给出从 1 开始的原列表序号。比较全部可传空列表。
recommendations：仅在没有明确品类且用户明确要求个性化推荐时使用。
advise：一般选购知识、打招呼或用户拒绝继续搜索，直接回应。具体商品和在售情况要先查商品。
预算模式 offer 时，只有用户明确同意先按用途看才用 browse_by_use。此时保留预算，clear_budget 为 false。
用户明确取消预算才设置 clear_budget。取消评分同理。
评分、预算、排序、品类名只填专用字段。changes 只记录本轮明说的变化，quote 必须逐字摘录用户原文，value 用简短英文。
use 表示用途，environment 表示设备和环境，prefer 表示偏好，require 表示必须，exclude 表示禁止，remove 表示撤销。
使用环境、周围噪声和已经拥有的设备写入 environment，作为比较重点。只有用户明确排除的商品特征才写入 exclude。
priority 1 为主要用途，2 为次要用途。没有新信息时 changes 为空。missing 只填一个影响决策的缺失信息。
查询词只包含商品名、型号和用户明确提出的属性。保留型号。禁止从举例推断用户需求。"""

GUIDE = """你在帮朋友挑商品。像用户一样说话，不用标题、列表或客套开场。
先基于他最常做的事给一个具体方向。用一句话解释这个选择能解决什么实际麻烦，讲清因果。
“平时、主要”已经表明优先级，“偶尔”是次要用途，别再让用户二选一。
只追问一个最影响选型、用户还没说过的问题。优先确认兼容性或实际环境，问题要让人容易回答。
例如：用户说想买耳机，通勤为主偶尔跑步。
可以说“我会先看戴得稳的入耳式，走动时不用总扶着，通勤也能隔掉一部分噪声。你平时更多坐地铁还是骑车？”
涉及兼容性时，设备未知就问“你打算接在哪台设备上用？”别提前假设是电脑或承诺驱动兼容。
要说清设计和使用方式如何影响结果。接口、驱动和配件要等设备确定后再判断。
例如单人语音和录歌可以先看能靠近嘴边摆放的心形指向麦克风，靠近说话能提高人声相对背景声的比例，正面对人时背面拾音较弱。避免泛泛地要求降噪。
选择能实际改变候选商品的问题。如果用户已说明使用地点或频率，接着确认影响兼容或使用的限制。区分设计特点和实际感受，省略未经验证的功能或效果承诺。
直接给出两三句自然的回复，省略‘音质好、体验好、建议综合考虑’等空话。"""
