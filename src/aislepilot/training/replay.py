"""Learn tool sequences from catalog observations in development evaluations."""

import argparse
import json
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from aislepilot.evaluation.capture import load
from aislepilot.memory.store import ShoppingGoal
from aislepilot.schemas.catalog import Product
from aislepilot.tools.product_search import matches, search_request
from aislepilot.verification import violations

ACTIONS = (
    "search_products",
    "get_product",
    "verify_constraints",
    "offer_by_use",
    "recommend",
    "empty",
)


@dataclass(frozen=True)
class Case:
    task: str
    catalog: str
    items: tuple
    accepted: tuple
    missing_currency: bool
    details: tuple


def cases(folder):
    for record in load(folder / "traces.jsonl"):
        if record["split"] != "dev":
            continue
        for result in record["results"]:
            if "goal" not in result:
                continue
            goal = ShoppingGoal.model_validate(result["goal"])
            events = [
                e
                for e in result["events"]
                if e["name"] in ("get_product", "search_products") and "result" in e
            ]
            if not events or not goal.query or events[0]["name"] != "search_products":
                continue
            catalogs = {e["result"]["catalog_id"] for e in events}
            if len(catalogs) != 1:
                raise ValueError("Mixed catalog versions")
            products = {}
            detail = []
            for event in events:
                data = event["result"]
                for raw in [data["item"]] if "item" in data else data["items"]:
                    p = Product.model_validate(raw)
                    ref = (p.product_id, p.source.dataset, p.source.record_id)
                    products[ref] = p
                    if "item" in data:
                        detail.append(ref)
            request = search_request(goal, by_use=goal.budget_mode == "by_use")
            valid = {key: p for key, p in products.items() if not violations(p, goal)}
            accepted = tuple(key for key, p in valid.items() if matches(p, request, goal))
            probe = search_request(goal, by_use=True)
            unknown = bool(
                not accepted
                and request.currency
                and any(
                    p.currency is None and p.price is not None and matches(p, probe, goal)
                    for p in valid.values()
                )
            )
            yield Case(
                record["id"], catalogs.pop(), tuple(products), accepted, unknown, tuple(detail)
            )


class Replay:
    def __init__(self, case):
        self.case = case
        self.searched = self.checked = self.read = self.done = False
        self.steps = 0

    def observe(self):
        return (
            self.searched,
            self.read,
            self.checked,
            bool(self.searched and self.case.items),
            bool(self.searched and self.case.details),
            bool(self.checked and self.case.accepted),
            bool(self.checked and self.case.missing_currency),
        )

    def step(self, action):
        if self.done or action not in ACTIONS:
            raise ValueError("Invalid transition")
        self.steps += 1
        reward = -0.25
        if action == "search_products" and not self.searched:
            self.searched = True
            reward = -0.04
        elif action == "get_product" and self.searched and self.case.details and not self.read:
            self.read = True
            reward = -0.04
        elif (
            action == "verify_constraints"
            and self.searched
            and not self.checked
            and (self.read or not self.case.details)
        ):
            self.checked = True
            reward = -0.04
        elif action in ("recommend", "empty", "offer_by_use"):
            self.done = True
            target = (
                "recommend"
                if self.case.accepted
                else "offer_by_use"
                if self.case.missing_currency
                else "empty"
            )
            reward = 1.0 if self.checked and action == target else -1.0
        if self.steps >= 7 and not self.done:
            self.done = True
            reward = -1.0
        return self.observe(), reward, self.done


def run(folder, seeds):
    rows = list(cases(folder))
    ids = sorted({row.task for row in rows})
    if len(ids) < 5:
        raise ValueError("Collect at least five development tasks")
    test_ids = set(ids[::5])
    train = [row for row in rows if row.task not in test_ids]
    test = [row for row in rows if row.task in test_ids]
    results = []
    for seed in seeds:
        rng = random.Random(seed)
        q = defaultdict(lambda: [0.0] * len(ACTIONS))

        def best(state, table=q):
            return max(range(len(ACTIONS)), key=table[state].__getitem__)

        for _ in range(3000):
            env = Replay(rng.choice(train))
            while not env.done:
                state = env.observe()
                choice = rng.randrange(len(ACTIONS)) if rng.random() < 0.25 else best(state)
                obs, reward, done = env.step(ACTIONS[choice])
                target = reward if done else reward + 0.95 * max(q[obs])
                q[state][choice] += 0.25 * (target - q[state][choice])
        success = 0
        costs = []
        for case in test:
            env = Replay(case)
            while not env.done:
                _, reward, _ = env.step(ACTIONS[best(env.observe())])
            costs.append(env.steps)
            success += reward == 1.0
        results.append(
            dict(seed=seed, success=success, total=len(test), mean_steps=statistics.mean(costs))
        )
    return {
        "dev_train": len(train),
        "dev_test": len(test),
        "catalogs": sorted({row.catalog for row in rows}),
        "missing_currency": sum(row.missing_currency for row in rows),
        "recorded_details": sum(bool(row.details) for row in rows),
        "test_ids": sorted(test_ids),
        "runs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = p.parse_args()
    result = run(args.folder, args.seeds)
    (args.folder / "replay.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["runs"])
