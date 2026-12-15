"""Bounded decisions over observed catalog results."""

import json
import re
from typing import Literal

from pydantic import Field

from aislepilot.agent.constraints import category, query_for
from aislepilot.events import emit
from aislepilot.schemas.catalog import ContractModel
from aislepilot.schemas.chat import ConversationMessage
from aislepilot.tools.base import Tool, ToolRegistry
from aislepilot.tools.product_search import matches, search_request
from aislepilot.verification import violations


class NextStep(ContractModel):
    action: Literal["rewrite_query", "next_page", "get_product", "stop"]
    query: str = Field(default="", max_length=180)


class NoArgs(ContractModel):
    pass


class Rewrite(ContractModel):
    query: str = Field(min_length=1, max_length=180)


def recovery_tools(tools):
    def action(name, schema, description):
        async def decide(params):
            return NextStep(action=name, **params.model_dump()).model_dump()

        return Tool(name, description, schema, decide)

    choices = [
        action("rewrite_query", Rewrite, "改写英文品类词，保留型号和用户要求。"),
        action("stop", NoArgs, "结束搜索，说明缺失条件。"),
    ]
    if tools.has_more:
        choices.append(action("next_page", NoArgs, "按原条件查询下一页。"))
    if tools.rejected:
        choices.append(action("get_product", NoArgs, "补查缺少证据的商品详情。"))
    return ToolRegistry(*choices)


async def recover(model, tools, context):
    messages = [
        ConversationMessage(
            role="system",
            content="按观察决定下一步。invalid 时去除查询语法，保留品类和型号。evidence 时优先查详情。换一批可翻页。条件由程序保留。无法改善就 stop。调用一个工具。",
        ),
        ConversationMessage(role="user", content=json.dumps(context, ensure_ascii=False)),
    ]
    if not tools.native_recovery:
        return await model.structured(messages, NextStep)
    registry = recovery_tools(tools)
    turn = await model.generate(messages, registry.specs)
    if len(turn.tool_calls) != 1:
        return NextStep(action="stop")
    result = await registry.execute(turn.tool_calls[0])
    if result.is_error:
        emit("tool_error", tool=result.name)
        return NextStep(action="stop")
    return NextStep.model_validate(result.content)


async def collect(model, tools, plan):
    state = tools.state
    goal = state.goal
    if plan.action == "recommendations" and state.visitor and not goal.query:
        tools._start("get_recommendations")
        response = tools.observe(await tools.rank.recommendations(state.visitor))
        request = search_request(goal.model_copy(update={"query": "recommendations"}))
        tools.observations = [
            p for p in response.items if matches(p, request, goal) and not violations(p, goal)
        ]
        return tools.observations
    query = goal.query
    page = 1
    simplified = False
    while tools.remaining:
        emit("status", text="正在搜索商品")
        items = await tools.search_products(
            different_products=plan.different_products, query=query, page=page
        )
        emit("observation", status=tools.status, count=len(items), remaining=tools.remaining)
        if items or tools.status in ("currency_missing", "repeated") or not tools.remaining:
            return items
        if (
            tools.status == "empty"
            and not tools.has_more
            and any(
                c.kind == "require" and c.value.casefold() == query.casefold()
                for c in goal.conditions
            )
        ):
            return []
        if tools.has_more and (
            plan.different_products
            or goal.min_price is not None
            or tools.status in ("empty", "duplicate", "category", "conflict")
        ):
            page += 1
            emit("decision", action="next_page", page=page)
            continue
        if not simplified and tools.status in ("empty", "category", "duplicate", "conflict"):
            simplified = True
            stripped = query
            for c in goal.conditions:
                if c.kind in ("prefer", "use", "environment") and c.value.isascii():
                    stripped = re.sub(
                        r"\b(?:for )?" + re.escape(c.value) + r"\b", " ", stripped, flags=re.I
                    )
            stripped = " ".join(stripped.split())
            if (
                stripped
                and category(stripped) == goal.category
                and query_for(goal, stripped) != query_for(goal, query)
            ):
                query = stripped
                page = 1
                emit("decision", action="rewrite_query", query=query)
                continue
        context = {
            "goal": goal.model_dump(),
            "query": query,
            "page": page,
            "has_more": tools.has_more,
            "status": tools.status,
            "suggestions": tools.suggestions,
            "remaining": tools.remaining,
            "missing": [p.title[:80] for p in tools.rejected[:3]],
        }
        step = await recover(model, tools, context)
        emit("decision", **step.model_dump())
        if step.action == "get_product" and tools.rejected:
            emit("status", text="正在核对商品详情")
            original = state.products
            try:
                state.products = tools.rejected[:3]
                details = await tools.get_products(list(range(1, len(state.products) + 1)))
                if details:
                    return list(details.values())
                tools.status = "evidence"
                if tools.has_more and tools.remaining:
                    page += 1
                    continue
                return []
            finally:
                state.products = original
        if step.action == "next_page" and tools.has_more:
            page += 1
        elif step.action == "rewrite_query" and step.query.strip():
            if goal.category and category(step.query) != goal.category:
                break
            query = step.query.strip()
            page = 1
        else:
            break
    return []
