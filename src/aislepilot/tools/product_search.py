"""Catalog retrieval, budget diagnosis and product evidence."""

import asyncio
import re

import httpx

from aislepilot.agent.constraints import query_for
from aislepilot.agent.headphones import title_key
from aislepilot.agent.ranking import reorder
from aislepilot.catalog_quality import eligible
from aislepilot.config import Settings
from aislepilot.events import emit
from aislepilot.integrations.rank import RankClient
from aislepilot.memory.store import SessionState, ShoppingGoal
from aislepilot.retrieval import retrieve
from aislepilot.reviews import aggregate
from aislepilot.schemas.catalog import Product, SearchRequest, SearchResponse
from aislepilot.verification import verify, violations


def evidence(item: Product, index: int, *, detail: bool = False, query: str = "") -> dict:
    fields = item.model_dump(include={"average_rating", "rating_number"})
    if item.price is not None and item.currency:
        fields.update(price=item.price, currency=item.currency)
        if item.currency_assumed:
            fields["currency_assumed"] = True
    fields.update(index=index, title=item.title[:200])
    limit = 260 if detail else 150
    fields["features"] = [{"field": s.field, "text": s.text[:limit]} for s in retrieve(item, query)]
    if detail and (opinions := aggregate(item.product_id)):
        fields["review_opinions"] = opinions
    return fields


def matches(item: Product, search: SearchRequest, goal: ShoppingGoal) -> bool:
    if (
        goal.min_price is not None
        and (search.currency or item.currency)
        and (item.price is None or item.price < goal.min_price)
    ):
        return False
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
        query=query_for(goal),
        max_price=None if by_use else goal.max_price,
        currency=None if by_use else goal.currency,
        min_rating=goal.min_rating,
        sort="relevance" if by_use and goal.sort == "price_asc" else goal.sort,
        top_k=24 if goal.category == "headphones" else 8,
        per_group_limit=1,
    )


class CatalogTools:
    def __init__(self, rank: RankClient, state: SessionState, settings: Settings) -> None:
        self.planner = settings.planner
        from aislepilot.tools.access import Catalog, Policy

        self.policy = Policy(
            settings.max_tool_calls, settings.tool_timeout_seconds, settings.allowed_tools, settings
        )
        self.rank = Catalog(rank, self.policy)
        self.native_recovery = settings.native_recovery
        self.state = state

        self.timeout = settings.tool_timeout_seconds
        self.calls: list[str] = []
        self.suggestions: list[str] = []
        self.status = "empty"
        self.seen = set()
        self.observations = []
        self.rejected = []
        self.catalog = None
        self.has_more = False
        self.page_strategy = None

    def preference_score(self, item):
        score = 0
        for c in self.state.goal.conditions:
            if c.kind not in ("prefer", "use"):
                continue
            attr = c.value.lower()
            if re.search("轻便|轻巧|lightweight", c.quote + attr):
                attr = "lightweight"
            if verify(item, attr).status == "supported":
                score += 1 / c.priority
        return score

    def observe(self, response):
        if self.catalog and response.catalog_id != self.catalog:
            raise httpx.DecodingError("Catalog changed during turn")
        self.catalog = response.catalog_id
        return response

    @property
    def remaining(self):
        return self.policy.remaining

    def _start(self, name: str) -> None:
        if self.remaining <= 0:
            raise httpx.DecodingError("Tool limit reached")

        self.calls.append(name)

    async def _search(self, request: SearchRequest) -> SearchResponse:
        signature = request.model_dump_json()
        if signature in self.seen:
            raise httpx.DecodingError("Repeated search")
        self.seen.add(signature)
        self._start("search_products")
        async with asyncio.timeout(self.timeout):
            return self.observe(await self.rank.search_products(request))

    async def search_products(
        self, *, different_products: bool = False, query: str | None = None, page: int = 1
    ) -> list[Product]:
        goal = self.state.goal
        by_use = goal.budget_mode == "by_use"
        request = search_request(goal, by_use=by_use)
        request = SearchRequest.model_validate(
            {
                **request.model_dump(),
                "query": query_for(goal, query),
                "page": page,
                "page_strategy": self.page_strategy if page > 1 else None,
            }
        )
        self.has_more = False
        self.suggestions = []
        self.rejected = []
        self.status = "empty"
        if request.model_dump_json() in self.seen:
            self.status = "repeated"
            return []
        try:
            response = await self._search(request)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 422:
                self.status = "invalid"
                return []
            raise
        self.suggestions = response.suggestions[:3]
        self.has_more = response.has_more
        self.page_strategy = response.page_strategy
        products = []
        seen = {p.product_id for p in self.state.products} if different_products else set()
        models = set()
        skipped = set()
        if different_products:
            for batch in self.state.batches:
                for ref in batch:
                    seen.add(ref.product_id)
                    models.add(title_key(ref.title))
        for item in response.items:
            if item.product_id in seen:
                skipped.add("duplicate")
                continue
            if not matches(item, request, goal):
                continue
            seen.add(item.product_id)
            model = title_key(item.title)
            if model in models:
                skipped.add("duplicate")
                emit("filtered", product_id=item.product_id, reason="duplicate")
                continue
            problems = violations(item, goal)
            if problems:
                if all(v.status == "unknown" for v in problems):
                    self.rejected.append(item)
                else:
                    skipped.add("conflict")
                continue
            if not await asyncio.to_thread(eligible, item, goal.category):
                reason = "category"
                skipped.add(reason)
                emit("filtered", product_id=item.product_id, reason=reason)
                continue
            models.add(model)
            products.append(item)
        if products:
            if goal.sort == "relevance":
                products = await asyncio.to_thread(reorder, products, goal, self.preference_score)
            products = products[:8]
            self.observations.extend(products)
            self.status = "found"
            return products

        if self.rejected:
            self.status = "evidence"
            return []
        if skipped:
            self.status = (
                "category"
                if "category" in skipped
                else "conflict"
                if "conflict" in skipped
                else "duplicate"
            )
        # A second lookup diagnoses missing currency. Its records stay out of the shortlist.
        if request.currency and self.remaining:
            probe = search_request(goal, by_use=True).model_copy(update={"query": request.query})
            if probe.model_dump_json() in self.seen:
                return []
            sample = await self._search(probe)
            if any(
                p.price is not None
                and p.currency is None
                and matches(p, probe, goal)
                and not violations(p, goal)
                for p in sample.items
            ):
                self.status = "currency_missing"
                goal.budget_mode = "offer"
        return []

    async def get_products(self, indices: list[int], *, source_products=None) -> dict[int, Product]:
        products = self.state.products if source_products is None else source_products
        result = {}
        goal = self.state.goal

        async def load(index):
            product = products[index - 1]
            try:
                async with asyncio.timeout(self.timeout):
                    response = self.observe(
                        await self.rank.get_product(
                            product.product_id,
                            dataset=product.source.dataset,
                            record_id=product.source.record_id,
                        )
                    )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    return None
                raise
            item = response.item
            if (
                item.product_id != product.product_id
                or item.source.dataset != product.source.dataset
                or item.source.record_id != product.source.record_id
            ):
                return None
            if not await asyncio.to_thread(eligible, item, goal.category):
                return None
            if violations(item, goal) or (
                goal.query
                and not matches(
                    item, search_request(goal, by_use=goal.budget_mode == "by_use"), goal
                )
            ):
                return None
            return item

        selected = [i for i in dict.fromkeys(indices) if 1 <= i <= len(products)][: self.remaining]
        for _ in selected:
            self._start("get_product")
        jobs = [asyncio.create_task(load(i)) for i in selected]
        try:
            loaded = await asyncio.gather(*jobs)
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        for index, item in zip(selected, loaded, strict=True):
            if item:
                result[index] = item
                products[index - 1] = item
                self.observations.append(item)
        self.status = "found" if result else "unavailable"
        return result
