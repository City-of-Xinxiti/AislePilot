"""AisleRank catalog client."""

from urllib.parse import quote

import httpx

from aislepilot.integrations.identity import ServiceAuth
from aislepilot.schemas.catalog import (
    ProductResponse,
    RecommendationResponse,
    SearchRequest,
    SearchResponse,
)


async def propagate(request):
    from aislepilot.events import observer

    if observer.get():
        from opentelemetry.propagate import inject

        inject(request.headers)


class RankClient:
    def __init__(self, base_url: str, timeout_seconds: float = 10, secret=None) -> None:
        self.auth = ServiceAuth(secret) if secret else None
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _get(self, path: str, params: dict) -> bytes:
        async with httpx.AsyncClient(
            event_hooks={"request": [propagate]},
            auth=self.auth,
            timeout=self.timeout_seconds,
            trust_env=False,
        ) as client:
            response = await client.get(f"{self.base_url}/v1/products/{path}", params=params)
            response.raise_for_status()
            return response.content

    async def recommendations(self, user_id: str) -> RecommendationResponse:
        async with httpx.AsyncClient(
            event_hooks={"request": [propagate]},
            auth=self.auth,
            timeout=self.timeout_seconds,
            trust_env=False,
        ) as client:
            response = await client.get(
                self.base_url + "/v1/recommendations", params={"user_id": user_id, "top_k": 8}
            )
            response.raise_for_status()
            return RecommendationResponse.model_validate_json(response.content)

    async def search_products(self, request: SearchRequest) -> SearchResponse:
        params = request.model_dump(exclude_none=True)
        params["q"] = params.pop("query")
        return SearchResponse.model_validate_json(await self._get("search", params))

    async def get_product(
        self, product_id: str, *, dataset: str, record_id: str
    ) -> ProductResponse:
        params = {"source_dataset": dataset, "source_record_id": record_id}
        body = await self._get(quote(product_id, safe=""), params)
        result = ProductResponse.model_validate_json(body)
        item = result.item
        if (item.product_id, item.source.dataset, item.source.record_id) != (
            product_id,
            dataset,
            record_id,
        ):
            raise httpx.DecodingError("Product identity mismatch")
        return result

    async def register(self, response, catalog):
        cards = [[p.product_id, p.source.dataset, p.source.record_id] for p in response.products]
        async with httpx.AsyncClient(
            event_hooks={"request": [propagate]},
            auth=self.auth,
            timeout=self.timeout_seconds,
            trust_env=False,
        ) as client:
            result = await client.post(
                self.base_url + "/v1/pilot/lists",
                json=dict(session_id=response.session_id, cards=cards, catalog=catalog),
            )
            result.raise_for_status()
            return result.json()["request_id"]
