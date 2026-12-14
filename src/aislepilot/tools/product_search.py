"""Catalog retrieval, budget diagnosis and product evidence."""

import asyncio
from typing import Literal

import httpx

from aislepilot.config import Settings
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionState, ShoppingGoal
from aislepilot.schemas.catalog import Product, SearchRequest, SearchResponse


def evidence(item: Product, index: int, *, detail: bool = False) -> dict:
    fields = item.model_dump(include={"average_rating", "rating_number"})
    if item.price is not None and item.currency:
        fields.update(price=item.price, currency=item.currency)
    fields.update(index=index, title=item.title[:200])
    facts = dict.fromkeys([*item.features, *item.description])
    limit = 260 if detail else 150
    fields["features"] = [text[:limit] for text in list(facts)[:5]]
    return fields


def matches(item: Product, search: SearchRequest, goal: ShoppingGoal) -> bool:
    if goal.budget_mode == "by_use" and item.currency and goal.max_price is not None:
        if item.currency != goal.currency or (
            item.price is not None and item.price > goal.max_price
        ):
            return False
    return (
        (search.currency is None or item.currency == search.currency)
        and (
            search.max_price is None or (item.price is not None and item.price <= search.max_price)
        )
        and (
            search.min_rating is None
            or (item.average_rating is not None and item.average_rating >= search.min_rating)
        )
    )


def search_request(goal: ShoppingGoal, *, by_use: bool = False) -> SearchRequest:
    return SearchRequest(
        query=goal.query,
        max_price=None if by_use else goal.max_price,
        currency=None if by_use else goal.currency,
        min_rating=goal.min_rating,
        sort="relevance" if by_use and goal.sort == "price_asc" else goal.sort,
        top_k=8,
        per_group_limit=1,
    )


class CatalogTools:
    def __init__(self, rank: RankClient, state: SessionState, settings: Settings) -> None:
        self.rank = rank
        self.state = state
        self.remaining = settings.max_tool_calls
        self.timeout = settings.tool_timeout_seconds
        self.calls: list[str] = []
        self.suggestions: list[str] = []
        self.status: Literal["found", "empty", "currency_missing", "unavailable"] = "empty"

    def _start(self, name: str) -> None:
        if self.remaining <= 0:
            raise httpx.DecodingError("Tool limit reached")
        self.remaining -= 1
        self.calls.append(name)

    async def _search(self, request: SearchRequest) -> SearchResponse:
        self._start("search_products")
        async with asyncio.timeout(self.timeout):
            return await self.rank.search_products(request)

    async def search_products(self, *, different_products: bool = False) -> list[Product]:
        goal = self.state.goal
        by_use = goal.budget_mode == "by_use"
        request = search_request(goal, by_use=by_use)
        try:
            response = await self._search(request)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 422:
                return []
            raise
        self.suggestions = response.suggestions[:3]
        products = []
        seen = {p.product_id for p in self.state.products} if different_products else set()
        for item in response.items:
            if item.product_id in seen or not matches(item, request, goal):
                continue
            seen.add(item.product_id)
            products.append(item)
        if products:
            self.status = "found"
            return products

        # A second lookup diagnoses missing currency. Its records stay out of the shortlist.
        if request.currency and self.remaining:
            sample = await self._search(search_request(goal, by_use=True))
            if any(p.price is not None and p.currency is None for p in sample.items):
                self.status = "currency_missing"
                goal.budget_mode = "offer"
        return []

    async def get_products(self, indices: list[int]) -> dict[int, Product]:
        products = self.state.products
        result = {}
        goal = self.state.goal
        for index in dict.fromkeys(indices):
            if not self.remaining:
                break
            if index < 1 or index > len(products):
                continue
            self._start("get_product")
            product = products[index - 1]
            try:
                async with asyncio.timeout(self.timeout):
                    response = await self.rank.get_product(
                        product.product_id,
                        dataset=product.source.dataset,
                        record_id=product.source.record_id,
                    )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    continue
                raise
            item = response.item
            if goal.query and not matches(
                item, search_request(goal, by_use=goal.budget_mode == "by_use"), goal
            ):
                continue
            result[index] = item
            products[index - 1] = item
        self.status = "found" if result else "unavailable"
        return result
