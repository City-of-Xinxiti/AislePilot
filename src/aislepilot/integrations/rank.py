"""B-05: Rank HTTP adapter slot. No HTTP requests are sent by this skeleton."""

from aislepilot.schemas.catalog import ProductResponse, SearchRequest, SearchResponse


class RankClient:
    def __init__(self, base_url: str, timeout_seconds: float = 10) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    async def search_products(self, request: SearchRequest) -> SearchResponse:
        """TODO: call GET /v1/products/search, mapping query to q; handle errors/timeouts."""
        raise NotImplementedError("B-05: implement the AisleRank search adapter")

    async def get_product(self, product_id: str) -> ProductResponse:
        """TODO: call GET /v1/products/{product_id}; validate the returned contract."""
        raise NotImplementedError("B-05: implement the AisleRank detail adapter")
