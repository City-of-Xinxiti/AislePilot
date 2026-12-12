"""B-02: define the read-only product search tool using the catalog contract."""

from aislepilot.schemas.catalog import SearchRequest, SearchResponse


class ProductSearchTool:
    async def search_products(self, request: SearchRequest) -> SearchResponse:
        """TODO: bind a fixture or Rank adapter; validate constraints and retain evidence."""
        raise NotImplementedError("B-02: implement the read-only product search tool")
