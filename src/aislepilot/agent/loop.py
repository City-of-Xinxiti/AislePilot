"""Decide, retrieve, compare, and remember what the shopper actually saw."""

import asyncio
import json
import logging
import re
import time

import httpx

from aislepilot.agent.constraints import ATTRS, category
from aislepilot.agent.decision import GUIDE, POLICY, Decision, one_question, update_goal
from aislepilot.agent.headphones import headband_change, normalize_fit
from aislepilot.agent.history import remember, resolve
from aislepilot.agent.planner import collect
from aislepilot.agent.recommend import clean, recommend
from aislepilot.agent.routing import (
    acquisition,
    dimension,
    direct,
    first_question,
    focus,
    guided_choice,
)
from aislepilot.config import Settings
from aislepilot.events import cited, emit, streaming
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionState
from aislepilot.models.base import ModelClient
from aislepilot.retrieval import relevant_preferences
from aislepilot.schemas.chat import ChatRequest, ChatResponse, ConversationMessage
from aislepilot.tools.product_search import CatalogTools, search_request
from aislepilot.verification import verify_cards

logger = logging.getLogger("aislepilot")


def planning_context(state: SessionState, user: ConversationMessage) -> list[ConversationMessage]:
    context = {
        "goal": state.goal.model_dump(exclude_none=True),
        "earlier_requests": state.summary,
        "confirmed_preferences": state.applicable_preferences,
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
        if "按用途" in tools.state.pending_question:
            filters = []
            if goal.max_price is not None:
                amount = f"{goal.max_price:g}"
                if goal.min_price is not None:
                    amount = f"{goal.min_price:g} 到 {amount}"
                filters.append(f"预算 {amount} {goal.currency}")
            if goal.min_rating is not None:
                filters.append(f"评分至少 {goal.min_rating:g} 分")
            summary = "、".join(filters)
            kept = f"已保留{summary}。" if summary else ""
            return f"{kept}这批商品也没标币种。要先按用途看，等确认币种后再核对预算吗？"
        return "有些匹配的商品有价格，但没标币种，无法确认是否在预算内。保留你的预算，先按用途挑几款看看吗？"
    if tools.status == "invalid":
        return "这组筛选条件暂时无法组合查询。可以告诉我商品名和型号吗？"
    if tools.status == "evidence":
        return "商品资料里缺少能确认这些要求的信息。你有想核对的具体型号吗？"
    exact = next(
        (
            c
            for c in goal.conditions
            if c.kind == "require" and re.match(r"^(?:型号|model\b)", c.quote, re.I)
        ),
        None,
    )
    if exact:
        return f"没找到型号为 {exact.value} 的商品。要保留其他要求，看看相近型号吗？"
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
        cited.set(set())
        emit("node", role="Clarifier")
        emit("status", text="正在整理选购条件")
        start = time.perf_counter()
        if state.preferences:
            state.recalled = await asyncio.to_thread(
                relevant_preferences, state.preferences, request.message + " " + state.goal.category
            )
        if state.goal.category == "headphones":
            conditions = {c.value.casefold(): c for c in state.goal.conditions}
            normalize_fit(conditions, "", state.turn)
            state.goal.conditions = list(conditions.values())
        if state.products and not state.batches:
            remember(state, state.products)
        historical = resolve(state, request.message)
        plan = None
        if historical is not None:
            plan = Decision(action="get_product", query=state.goal.query, brief=state.goal.brief)
        elif state.goal.conflicts and re.fullmatch(
            r"(?:必须有|必须|一定要|要排除|排除|不要)[。！ ]*", request.message
        ):
            from aislepilot.memory.store import Constraint

            key = state.goal.conflicts[0]
            plan = Decision(
                action="search_products", query=state.goal.query, brief=state.goal.brief
            )
            plan.changes = [
                Constraint(
                    kind="exclude" if re.search("排除|不要", request.message) else "require",
                    value=key,
                    quote=request.message,
                )
            ]
        elif state.goal.query and re.fullmatch(
            r"(?:(?:再|请|帮我)?换(?:一批|几款|一组|其他的)|看看别的)[吧。！ ]*", request.message
        ):
            plan = Decision(
                action="search_products",
                query=state.goal.query,
                brief=state.goal.brief,
                different_products=True,
            )
        elif state._resume:
            plan = Decision.model_validate(state._resume)
            emit("resume", stage="understand")
        elif self.settings.fast_path:
            plan = direct(request.message, state)
        if plan is None and self.settings.fast_path and self.settings.clarification != "model":
            plan = first_question(request.message, state)
        local = plan is not None
        if plan is None:
            context = planning_context(state, user)
            if (category(request.message) or state.goal.category) == "headphones":
                context[
                    0
                ].content += "\n不喜欢、不想要、不接受的特征写入 exclude，头戴式用 over-ear。轻便等期望写入 prefer。"
            plan = await self.model.structured(context, Decision)
        if (
            self.settings.clarification != "model"
            and acquisition(request.message, state)
            and plan.action in ("advise", "search_products")
            and plan.max_price is None
            and plan.min_rating is None
        ):
            plan.action = "clarify"
        emit(
            "phase",
            stage="understand",
            duration=round((time.perf_counter() - start) * 1000),
            local=local,
        )
        explicit_search = re.search(
            r"(?:^find\b|^show me\b|帮我找|给我看|搜一下|找几款|^找\S|直接推荐|列出|^(?:改成|改为|换成|预算改|评分改))",
            request.message,
            re.I,
        )
        if (
            plan.action == "search_products"
            and not state.turn
            and self.settings.clarification != "model"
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
        if (
            (category(request.message) or state.goal.category) == "headphones"
            and headband_change(request.message)
            and plan.action in ("advise", "clarify", "recommendations")
            and state.turn
            and not re.search("为什么|区别|怎么用|算了|别找", request.message)
        ):
            plan.action = "search_products"
        plan_start = time.perf_counter()
        state._checkpoint = plan.model_dump(mode="json")
        if historical is not None:
            state.goal.intent = "get_product"
            state.turn += 1
            goal = state.goal
        else:
            goal = update_goal(state, plan, request.message)
        emit("phase", stage="plan", duration=round((time.perf_counter() - plan_start) * 1000))
        emit("plan", action=plan.action, new_topic=plan.new_topic)
        tools = CatalogTools(self.rank, state, self.settings)
        products = []
        action = plan.action
        if goal.conflicts:
            key = goal.conflicts[0]
            label = ATTRS.get(key, key)
            reply = f"你提到了两种相反的要求。{label}是必须有，还是要排除？"
        elif all(
            any(c.kind == "require" and c.value == attr for c in goal.conditions)
            for attr in ("over-ear", "in-ear")
        ):
            reply = "头戴式和入耳式是两种不同的佩戴方式。你更想看哪一种？"
        elif (goal.max_price is not None or goal.sort == "price_asc") and not goal.currency:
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
            choice = None
            if action == "clarify":
                sample = []
                if (
                    self.settings.clarification == "gain"
                    and not state.products
                    and goal.query
                    and not goal.max_price
                ):
                    try:
                        sample = await tools.search_products()
                    except (httpx.HTTPError, TimeoutError):
                        sample = []
                pick = focus(state, self.settings.clarification, sample)
                if self.settings.clarification in ("hybrid", "rules"):
                    choice = guided_choice(state, request.message)
                    key, guide = dimension(state, request.message)
                    if key:
                        pick = key
                        instruction += "\n本轮选购重点：" + guide
                if choice:
                    pick = choice[0]
                emit(
                    "clarification",
                    strategy=self.settings.clarification,
                    attribute=pick,
                    sample_size=len(sample or state.products),
                )
                instruction += "\n结合当前需求和已经回答的内容，回答后只问一个问题。" + json.dumps(
                    {
                        "goal": goal.model_dump(exclude_none=True),
                        "asked": state.asked,
                        "consider": pick,
                    },
                    ensure_ascii=False,
                )
                if pick:
                    state.asked = (state.asked + [pick])[-8:]
                if pick == "device":
                    instruction += "先说明麦克风的摆位和拾音方向如何帮助主要用途，再确认连接设备。等用户回答后再谈接口。"
            messages = [
                ConversationMessage(role="system", content=instruction),
                *state.messages,
                user,
            ]
            if choice:
                reply = choice[1]
            elif streaming.get() and hasattr(self.model, "stream_answer"):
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
            if historical is not None:
                indices = list(range(1, len(historical) + 1))
            if not indices or any(
                i < 1 or i > len(historical if historical is not None else state.products)
                for i in indices
            ):
                reply = "你指的是哪一款？发一下商品名或列表里的序号就行。"
            else:
                emit("status", text="正在查询商品详情")
                details = await tools.get_products(indices, source_products=historical)
                if len(details) != len(set(indices)):
                    reply = "有商品的详情暂时无法确认。要按原来的要求重新找几款吗？"
                else:
                    reply, products = await recommend(
                        self.model,
                        state,
                        request.message,
                        details,
                        detail=True,
                        single=self.settings.single_pass,
                    )
        elif not goal.query and not (action == "recommendations" and state.visitor):
            reply = "你主要想用它做什么？"
        else:
            start = time.perf_counter()
            candidates = await collect(self.model, tools, plan)
            emit("phase", stage="catalog", duration=round((time.perf_counter() - start) * 1000))
            if candidates:
                emit("node", role="Comparator")
                emit("status", text="正在比较候选商品")
                generated_at = time.perf_counter()
                reply, products = await recommend(
                    self.model,
                    state,
                    request.message,
                    dict(enumerate(candidates, 1)),
                    detail=False,
                    single=self.settings.single_pass,
                )
                emit(
                    "phase",
                    stage="generate",
                    duration=round((time.perf_counter() - generated_at) * 1000),
                )
            else:
                reply = empty_reply(tools)
            if products:
                state.products = products
                remember(state, products)
        if products:
            if any(p.product_id not in cited.get() for p in products):
                emit("missing_citation")
            request_goal = (
                goal if goal.query else goal.model_copy(update={"query": "recommendations"})
            )
            emit("node", role="Verifier")
            verified_at = time.perf_counter()
            verify_cards(
                products,
                tools.observations,
                goal,
                search_request(request_goal, by_use=goal.budget_mode == "by_use"),
            )
            emit(
                "phase", stage="verify", duration=round((time.perf_counter() - verified_at) * 1000)
            )
        state._catalog = tools.catalog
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
        if state.pending_question and reply.strip().endswith(state.pending_question):
            emit("repeated_question")
        state.pending_question = reply.splitlines()[-1] if reply.endswith(("？", "?")) else ""
        goal.missing_information = re.split(r"[。！!]", state.pending_question)[-1].strip()
        state.messages.extend([user, ConversationMessage(role="assistant", content=reply)])
        return ChatResponse(session_id=state.session_id, reply=reply, products=products)
