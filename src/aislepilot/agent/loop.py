"""Decide, retrieve, compare, and remember what the shopper actually saw."""

import json
import logging
import re

import httpx

from aislepilot.agent.constraints import category
from aislepilot.agent.decision import GUIDE, POLICY, Decision, one_question, update_goal
from aislepilot.agent.planner import collect
from aislepilot.agent.recommend import clean, recommend
from aislepilot.config import Settings
from aislepilot.events import emit, streaming
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionState
from aislepilot.models.base import ModelClient
from aislepilot.schemas.chat import ChatRequest, ChatResponse, ConversationMessage
from aislepilot.tools.product_search import CatalogTools, search_request
from aislepilot.verification import verify_cards

logger = logging.getLogger("aislepilot")


def planning_context(state: SessionState, user: ConversationMessage) -> list[ConversationMessage]:
    context = {
        "goal": state.goal.model_dump(exclude_none=True),
        "confirmed_preferences": state.preferences,
        "last_question": state.pending_question,
        "displayed": [
            {"index": i, "title": p.title[:140]} for i, p in enumerate(state.products, 1)
        ],
    }
    history = [m.model_copy(update={"content": (m.content or "")[:500]}) for m in state.messages]
    return [
        ConversationMessage(
            role="system",
            content=POLICY + "\n当前购物记录\n" + json.dumps(context, ensure_ascii=False),
        ),
        *history,
        user,
    ]


def empty_reply(tools: CatalogTools) -> str:
    goal = tools.state.goal
    if tools.status == "currency_missing":
        return "有些匹配的商品有价格，但没标币种，无法确认是否在预算内。保留你的预算，先按用途挑几款看看吗？"
    if tools.status == "invalid":
        return "这组筛选条件暂时无法组合查询。可以告诉我商品名和型号吗？"
    if tools.status == "evidence":
        return "商品资料里缺少能确认这些要求的信息。你有想核对的具体型号吗？"
    if tools.suggestions:
        return f"这次没找到完全匹配的商品。要试试搜「{tools.suggestions[0]}」吗？"
    if goal.min_rating is not None:
        return (
            f"按当前条件没找到评分至少 {goal.min_rating:g} 的商品。要保留其他要求，放宽评分看看吗？"
        )
    if goal.max_price is not None and goal.budget_mode == "strict":
        return "没找到符合当前预算的商品。你希望调整预算，还是换一种款式？"
    return "没找到和这些要求匹配的商品。你最想保留哪个条件？"


class AgentLoop:
    def __init__(self, model: ModelClient, rank: RankClient, settings: Settings) -> None:
        self.model = model
        self.rank = rank
        self.settings = settings

    async def run(self, request: ChatRequest, state: SessionState) -> ChatResponse:
        user = ConversationMessage(role="user", content=request.message)
        emit("status", text="正在整理选购条件")
        plan = await self.model.structured(planning_context(state, user), Decision)
        explicit_search = re.search(
            r"(?:^find\b|^show me\b|帮我找|给我看|搜一下|找几款|^找\S|直接推荐|列出|^(?:改成|改为|换成|预算改|评分改))",
            request.message,
            re.I,
        )
        if (
            plan.action == "search_products"
            and not state.turn
            and not explicit_search
            and re.search(r"新手|刚开始|刚入门|初学|beginner", request.message, re.I)
            and re.search(r"想买|想挑|想选|怎么选|how to choose", request.message, re.I)
            and plan.max_price is None
            and plan.min_rating is None
            and not re.search(r"必须|一定要|不要|型号|预算|\d|must|exclude", request.message, re.I)
        ):
            plan.action = "clarify"
        if (
            plan.action == "clarify"
            and (plan.query or state.goal.query or category(request.message))
            and (
                explicit_search or (state.pending_question and not plan.new_topic and plan.changes)
            )
        ):
            plan.action = "search_products"
        goal = update_goal(state, plan, request.message)
        tools = CatalogTools(self.rank, state, self.settings)
        products = []
        action = plan.action
        if (goal.max_price is not None or goal.sort == "price_asc") and not goal.currency:
            reply = "你希望用哪种货币筛选价格？"
        elif action == "browse_by_use" and goal.budget_mode != "by_use":
            reply = "我会继续按你的预算筛选。还有哪些条件可以调整？"
        elif action in ("clarify", "advise"):
            instruction = (
                GUIDE
                if action == "clarify"
                else (
                    "用用户的语言直接回答当前问题。结合已知需求解释取舍，尊重用户拒绝。"
                    "只谈选购方法，具体商品和报价需要先检索。简洁自然，省略开场白。"
                )
            )
            messages = [
                ConversationMessage(role="system", content=instruction),
                *state.messages,
                user,
            ]
            if streaming.get() and hasattr(self.model, "stream_answer"):
                reply = clean(await self.model.stream_answer(messages))
            else:
                reply = clean((await self.model.generate(messages, [])).content or "")
            if re.search(r"[?？]", reply):
                reply = one_question(reply)
        elif action == "get_product":
            explicit = re.findall(
                r"第\s*(\d+|一|二|三|四|五|六|七|八|九|十)\s*(?:件|款|个|把|台|支)", request.message
            )
            indices = (
                [int(v) if v.isdecimal() else "一二三四五六七八九十".index(v) + 1 for v in explicit]
                or plan.indices
                or list(range(1, len(state.products) + 1))
            )
            if not indices or any(i < 1 or i > len(state.products) for i in indices):
                reply = "你指的是哪一款？发一下商品名或列表里的序号就行。"
            else:
                emit("status", text="正在查询商品详情")
                details = await tools.get_products(indices)
                if len(details) != len(set(indices)):
                    reply = "有商品的详情暂时无法确认。要按原来的要求重新找几款吗？"
                else:
                    reply, products = await recommend(
                        self.model, state, request.message, details, detail=True
                    )
        elif not goal.query and not (action == "recommendations" and state.visitor):
            reply = "你主要想用它做什么？"
        else:
            candidates = await collect(self.model, tools, plan)
            if candidates:
                emit("status", text="正在比较候选商品")
                reply, products = await recommend(
                    self.model, state, request.message, dict(enumerate(candidates, 1)), detail=False
                )
            else:
                reply = empty_reply(tools)
            state.products = products
        if products:
            request_goal = (
                goal if goal.query else goal.model_copy(update={"query": "recommendations"})
            )
            verify_cards(
                products,
                tools.observations,
                goal,
                search_request(request_goal, by_use=goal.budget_mode == "by_use"),
            )
        emit("final", action=action, tools=tools.calls, status=tools.status)
        if not reply.strip():
            raise httpx.DecodingError("Empty shopping reply")
        logger.info(
            "action=%s tools=%s budget_mode=%s cards=%d",
            action,
            ",".join(tools.calls),
            goal.budget_mode,
            len(products),
        )
        state.pending_question = reply.splitlines()[-1] if reply.endswith(("？", "?")) else ""
        goal.missing_information = re.split(r"[。！!]", state.pending_question)[-1].strip()
        state.messages.extend([user, ConversationMessage(role="assistant", content=reply)])
        return ChatResponse(session_id=state.session_id, reply=reply, products=products)
