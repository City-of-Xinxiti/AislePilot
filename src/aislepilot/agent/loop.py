"""Decide, retrieve, compare, and remember what the shopper actually saw."""

import json
import logging
import re

import httpx

from aislepilot.agent.decision import GUIDE, POLICY, Decision, one_question, update_goal
from aislepilot.agent.recommend import clean, recommend
from aislepilot.config import Settings
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionState
from aislepilot.models.base import ModelClient
from aislepilot.schemas.chat import ChatRequest, ChatResponse, ConversationMessage
from aislepilot.tools.product_search import CatalogTools

logger = logging.getLogger("aislepilot")


def planning_context(state: SessionState, user: ConversationMessage) -> list[ConversationMessage]:
    context = {
        "goal": state.goal.model_dump(exclude_none=True),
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
        plan = await self.model.structured(planning_context(state, user), Decision)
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
            reply = clean((await self.model.generate(messages, [])).content or "")
            if re.search(r"[?？]", reply):
                reply = one_question(reply)
        elif action == "get_product":
            indices = plan.indices or list(range(1, len(state.products) + 1))
            if not indices or any(i < 1 or i > len(state.products) for i in indices):
                reply = "你指的是哪一款？发一下商品名或列表里的序号就行。"
            else:
                details = await tools.get_products(indices)
                if len(details) != len(set(indices)):
                    reply = "有商品的详情暂时无法确认。要按原来的要求重新找几款吗？"
                else:
                    reply, products = await recommend(
                        self.model, state, request.message, details, detail=True
                    )
        elif not goal.query:
            reply = "你主要想用它做什么？"
        else:
            candidates = await tools.search_products(different_products=plan.different_products)
            if candidates:
                reply, products = await recommend(
                    self.model, state, request.message, dict(enumerate(candidates, 1)), detail=False
                )
            else:
                reply = empty_reply(tools)
            if products:
                state.products = products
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
        state.messages.extend([user, ConversationMessage(role="assistant", content=reply)])
        return ChatResponse(session_id=state.session_id, reply=reply, products=products)
