"""Exact replay of Rank requests, independent of current catalog contents."""

import hashlib
import json

from aislepilot.evaluation.capture import load, plain
from aislepilot.schemas.catalog import ProductResponse, RecommendationResponse, SearchResponse


def signature(name, args, kwargs):
    return json.dumps([name, plain(args), kwargs], sort_keys=True)


class Snapshot:
    def __init__(self, folder):
        with (folder / "traces.jsonl").open("rb") as file:
            self.fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        self.items = {}
        for row in load(folder / "traces.jsonl"):
            for result in row["results"]:
                for event in result["events"]:
                    if (
                        event["name"] in ("get_product", "search_products", "recommendations")
                        and "result" in event
                    ):
                        k = signature(event["name"], event["args"], event["kwargs"])
                        self.items.setdefault(k, event["result"])
        if not self.items:
            raise ValueError("Snapshot contains no product observations")

    def __getattr__(self, name):
        schema = {
            "search_products": SearchResponse,
            "get_product": ProductResponse,
            "recommendations": RecommendationResponse,
        }[name]

        async def replay(*args, **kwargs):
            k = signature(name, args, kwargs)
            if k not in self.items:
                raise MissingObservation(name)
            return schema.model_validate(self.items[k])

        return replay


class MissingObservation(Exception):
    pass
