"""Local stdio interface for the read-only AislePilot shopping tools."""

import asyncio
import json
import sys
from dataclasses import asdict

import httpx
from pydantic import Field, ValidationError

from aislepilot.config import Settings
from aislepilot.integrations.rank import RankClient
from aislepilot.schemas.catalog import ContractModel, NonEmptyText, SearchRequest
from aislepilot.schemas.chat import ToolCall
from aislepilot.tools.base import Tool, ToolRegistry
from aislepilot.tools.product_search import evidence
from aislepilot.verification import verify


class Reference(ContractModel):
    product_id: NonEmptyText
    dataset: NonEmptyText
    record_id: NonEmptyText


class ComparisonRequest(ContractModel):
    items: list[Reference] = Field(min_length=1, max_length=3)
    attributes: list[NonEmptyText] = Field(default_factory=list, max_length=8)
    question: str = Field(default="", max_length=256)


def registry(rank, allowed=None):
    async def search(request):
        return (await rank.search_products(request)).model_dump(mode="json")

    async def get(ref):
        return (await rank.get_product(**ref.model_dump())).item

    async def detail(ref):
        return (await get(ref)).model_dump(mode="json")

    async def compare(request):
        async def one(ref, index):
            product = await get(ref)
            result = await asyncio.to_thread(
                evidence,
                product,
                index,
                detail=True,
                query=request.question + " " + " ".join(request.attributes),
            )
            return {
                "item": ref.model_dump(),
                "evidence": result,
                "attributes": [
                    asdict(verify(product, attr.casefold())) for attr in request.attributes
                ],
            }

        return {
            "products": await asyncio.gather(
                *(one(ref, i) for i, ref in enumerate(request.items, 1))
            )
        }

    tools = [
        Tool("search_products", "按品类、预算和评分搜索商品", SearchRequest, search),
        Tool("get_product", "读取指定来源记录的商品详情", Reference, detail),
        Tool("compare_products", "核对商品属性、资料和评论观点", ComparisonRequest, compare),
    ]
    return ToolRegistry(*(t for t in tools if allowed is None or t.spec.name in allowed))


async def dispatch(message, tools):
    def error(code, description):
        return {
            "jsonrpc": "2.0",
            "id": message.get("id"),
            "error": {"code": code, "message": description},
        }

    if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return error(-32600, "Invalid Request")
    if "id" not in message:
        return None
    method = message["method"]
    if method == "initialize":
        result = {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "aislepilot", "version": "0.1.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {
            "tools": [
                {"name": s.name, "description": s.description, "inputSchema": s.parameters}
                for s in tools.specs
            ]
        }
    elif method == "tools/call":
        params = message.get("params")
        if (
            not isinstance(params, dict)
            or not isinstance(params.get("name"), str)
            or params["name"] not in tools.tools
        ):
            return error(-32602, "Unknown tool")
        try:
            call = ToolCall(
                call_id=str(message["id"]),
                name=params["name"],
                arguments=params.get("arguments", {}),
            )
        except ValidationError:
            return error(-32602, "Invalid arguments")
        try:
            outcome = await tools.execute(call)
            result = {
                "isError": outcome.is_error,
                "content": [
                    {"type": "text", "text": json.dumps(outcome.content, ensure_ascii=False)}
                ],
            }
        except (PermissionError, TimeoutError, httpx.HTTPError, ValidationError):
            result = {
                "isError": True,
                "content": [{"type": "text", "text": "商品查询失败，请重试。"}],
            }
    else:
        return error(-32601, "Method not found")
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


async def main():
    cfg = Settings()
    from uuid import uuid4

    from aislepilot.integrations.identity import correlation, principal
    from aislepilot.tools.access import Catalog, Policy

    principal.set("mcp-" + uuid4().hex)
    rank = RankClient(str(cfg.rank_base_url), cfg.tool_timeout_seconds, cfg.service_secret)
    for line in sys.stdin.buffer:
        try:
            correlation.set(uuid4().hex)
            value = json.loads(line)
            tools = registry(
                Catalog(
                    rank,
                    Policy(cfg.max_tool_calls, cfg.tool_timeout_seconds, cfg.allowed_tools, cfg),
                ),
                cfg.allowed_tools,
            )
            response = await dispatch(value if isinstance(value, dict) else {}, tools)
        except (UnicodeError, json.JSONDecodeError):
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        if response:
            print(json.dumps(response), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
