"""Shopping intent, user preferences and the next action."""

import re
from typing import Literal

from pydantic import Field

from aislepilot.memory.store import SessionState, ShoppingGoal
from aislepilot.schemas.catalog import ContractModel, Currency, Price


class Decision(ContractModel):
    action: Literal["clarify", "search_products", "get_product", "advise", "browse_by_use"]
    brief: str = Field(description="当前目标，保留使用场景、设备、必须项、排除项和偏好优先级")
    query: str = Field(description="英文商品名和关键属性，延续原品类时可留空", max_length=256)
    new_topic: bool = False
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


MONEY = re.compile(
    r"[$€£¥￥]|美元|美金|欧元|英镑|人民币|日元|港币|港元|\d\s*元|"
    r"(?<![a-z])(?:USD|CNY|EUR|GBP|RMB|HKD|JPY|dollars?|euros?|pounds?|yuan)(?![a-z])",
    re.I,
)


def update_goal(state: SessionState, plan: Decision, text: str) -> ShoppingGoal:
    old = state.goal
    if plan.new_topic and plan.action != "browse_by_use":
        old = ShoppingGoal()
        state.products.clear()
        state.messages.clear()
    goal = old.model_copy()
    goal.brief = plan.brief.strip() or old.brief
    goal.query = plan.query.strip() or old.query
    if plan.clear_rating:
        goal.min_rating = None
    elif plan.min_rating is not None:
        goal.min_rating = plan.min_rating
    if plan.sort:
        goal.sort = plan.sort
    accepting_offer = (
        plan.action == "browse_by_use"
        and old.budget_mode == "offer"
        and not re.search(
            r"不想|不要|不用|算了|不行|不可以|不接受|^不[，。！ ]?|\bno\b", text.strip(), re.I
        )
    )
    if accepting_offer:
        goal.budget_mode = "by_use"
        goal.query = old.query
        goal.brief = old.brief
    elif plan.clear_budget and plan.action != "browse_by_use":
        goal.max_price = goal.currency = None
        if goal.sort == "price_asc":
            goal.sort = "relevance"
    else:
        if plan.max_price is not None:
            goal.max_price = plan.max_price
        if (
            (goal.max_price is not None or goal.sort == "price_asc")
            and plan.currency
            and (MONEY.search(text) or plan.currency in text.upper())
        ):
            goal.currency = plan.currency
    if (goal.max_price, goal.currency) != (old.max_price, old.currency):
        goal.budget_mode = "strict"
    if plan.action == "advise" and old.budget_mode == "offer":
        goal.budget_mode = "strict"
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
例如刚说想买麦克风打游戏兼录歌，设备未知时先澄清连接设备。
如果已追问过，用户给了信息且品类明确，就开始找商品。预算可选，只有金额缺少币种才问币种。
search_products：明确要看商品、给出具体条件、要求换一批或回答了关键问题，就搜索。
query 使用精简英文品类和关键特征，区分商品和配件，保留型号。用途留在 brief。
无线、蓝牙、防水、便携、降噪等明确硬条件可用 must wireless、exclude bluetooth 等，
预算和评分只用独立字段。只填用户新给的数字，其余为 null。美元 USD，人民币 CNY。
未给预算和币种时两项都留空。金额缺少币种时仍保存金额。回答上轮问题时 new_topic 为 false。
get_product：追问或比较已展示的商品，用 indices 给出从 1 开始的原列表序号。比较全部可传空列表。
advise：一般选购知识、打招呼或用户拒绝继续搜索，直接回应。具体商品和在售情况要先查商品。
预算模式 offer 时，只有用户明确同意先按用途看才用 browse_by_use。此时保留预算，clear_budget 为 false。
用户明确取消预算才设置 clear_budget。取消评分同理。"""

GUIDE = """你在帮朋友挑商品。像用户一样说话，不用标题、列表或客套开场。
先基于他最常做的事给一个具体方向。用一句话解释这个选择能解决什么实际麻烦，讲清因果。
“平时、主要”已经表明优先级，“偶尔”是次要用途，别再让用户二选一。
只追问一个最影响选型、用户还没说过的问题。优先确认兼容性或实际环境，问题要让人容易回答。
例如：用户说想买耳机，通勤为主偶尔跑步。
可以说“我会先看戴得稳的入耳式，走动时不用总扶着，通勤也能隔掉一部分噪声。你平时更多坐地铁还是骑车？”
涉及兼容性时，设备未知就问“你打算接在哪台设备上用？”别提前假设是电脑或承诺驱动兼容。
要说清设计和使用方式如何影响结果。比如出声的位置和距离会影响收音，连接设备决定接口。
直接给出两三句自然的回复，省略‘音质好、体验好、建议综合考虑’等空话。"""
