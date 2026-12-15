"""Generated shopping tasks with observable changes, strict budgets and held-out families."""

import argparse
import hashlib
import json
import random
from pathlib import Path

ACTIONS = ("clarify", "search_products", "get_product", "verify_constraints", "recommend", "empty")
FAMILIES = (
    "钢琴",
    "音箱",
    "调音台",
    "萨克斯",
    "吹风机",
    "眉笔",
    "粉底",
    "洗碗机",
    "烤箱",
    "加湿器",
)
TEMPLATES = (
    "请找{}",
    "给我推荐{}",
    "想买{}",
    "看看{}",
    "帮选{}",
    "搜一下{}",
    "挑一个{}",
    "有没有{}",
    "我在选{}",
    "我需要{}",
)


class Episode:
    def __init__(self, task):
        self.task = task
        self.currency = None if task["ask"] else "USD"
        self.items = None
        self.verified = False
        self.done = False
        self.steps = 0

    def observation(self):
        return {
            "request": self.task["text"],
            "budget": self.task["budget"],
            "currency": self.currency,
            "candidates": self.items,
            "verified": self.verified,
        }

    def expert(self):
        if not self.currency:
            return "clarify"
        if self.items is None:
            return "search_products"
        if not self.items:
            return "empty"
        if any("compatible" not in i for i in self.items):
            return "get_product"
        if not self.verified:
            return "verify_constraints"
        return "recommend"

    def step(self, action):
        if self.done:
            raise ValueError("Episode ended")
        self.steps += 1
        if action != self.expert():
            self.done = self.steps >= 7 or action in ("recommend", "empty")
            return -1.0 if self.done else -0.25
        if action == "clarify":
            self.currency = "USD"
        elif action == "search_products":
            self.items = [
                {k: v for k, v in item.items() if k != "compatible" or not self.task["partial"]}
                for item in self.task["catalog"]
                if item["price"] <= self.task["budget"]
            ]
        elif action == "get_product":
            self.items = [
                dict(i) for i in self.task["catalog"] if i["price"] <= self.task["budget"]
            ]
        elif action == "verify_constraints":
            self.items = [i for i in self.items if i["compatible"]]
            self.verified = True
        else:
            self.done = True
            return 1.0
        self.done = self.steps >= 7
        return -1.0 if self.done else -0.04


class ShoppingEnv:
    """Resettable tool policy environment for offline rollouts."""

    def __init__(self, rows):
        self.tasks = {r["id"]: r for r in rows}
        self.episode = None

    def reset(self, task_id, seed=42):
        row = self.tasks[task_id]
        catalog = row["catalog"].copy()
        random.Random(seed).shuffle(catalog)
        self.episode = Episode({**row, "catalog": catalog})
        return self.episode.observation(), {"task_id": task_id, "seed": seed}

    def step(self, action):
        env = self.episode
        if env is None:
            raise ValueError("Reset before stepping")
        if action not in ACTIONS:
            raise ValueError("Unknown action")
        expected = env.expert()
        reward = env.step(action)
        terminated = env.done and action in ("recommend", "empty")
        truncated = env.done and not terminated
        info = {
            "steps": env.steps,
            "success": reward == 1,
            "valid": expected == action,
            "reward": {
                "success": float(reward == 1),
                "cost": reward if reward == -0.04 else 0.0,
                "failure": reward if reward < -0.04 else 0.0,
            },
        }
        return env.observation(), reward, terminated, truncated, info


def generate(per_family=100):
    if per_family < 1:
        raise ValueError("Choose a positive family size")
    for n in range(per_family * len(FAMILIES)):
        rng = random.Random(n)
        family = n // per_family
        budget = rng.randint(30, 500)
        ask = bool(n % 2)
        partial = bool((n // 2) % 2)
        text = (
            TEMPLATES[family].format(FAMILIES[family])
            + f"，预算{budget}"
            + ("" if ask else "美元")
            + "，必须兼容设备"
            + str(n % per_family)
        )
        task = {
            "id": n,
            "split": "train" if family < 8 else "test",
            "text": text,
            "family": family,
            "ask": ask,
            "budget": budget,
            "partial": partial,
            "catalog": [
                {
                    "id": n * 10 + j,
                    "price": budget + rng.randint(-20, 30),
                    "compatible": rng.choice([True, False]),
                }
                for j in range(3)
            ],
        }
        env = Episode(task)
        trajectory = []
        while not env.done:
            action = env.expert()
            reject = rng.choice([a for a in ACTIONS if a != action])
            trajectory.append(
                {
                    "observation": env.observation(),
                    "chosen": action,
                    "rejected": reject,
                    "reward": env.step(action),
                }
            )
        if trajectory[-1]["reward"] != 1 or (
            trajectory[-1]["chosen"] == "recommend"
            and not all(i["compatible"] and i["price"] <= budget for i in env.items)
        ):
            raise ValueError(n)
        yield {**task, "trajectory": trajectory}


def export(folder: Path, per_family=100):
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(generate(per_family))
    assert len({t["text"] for t in rows}) == len(rows)
    for split in ("train", "test"):
        with (folder / f"{split}.jsonl").open("w", encoding="utf8") as out:
            for row in rows:
                if row["split"] == split:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def dataset(folder: Path, per_family=375, pairs=1000):
    rows = export(folder, per_family)
    train = [r for r in rows if r["split"] == "train"]
    rng = random.Random(42)
    if pairs > len(train) or pairs < 1:
        raise ValueError("Choose up to one preference per training scenario")
    with (folder / "preferences.jsonl").open("w", encoding="utf8") as out:
        for source in rng.sample(train, pairs):
            trajectory = source["trajectory"]
            index = rng.randrange(len(trajectory))
            step = trajectory[index]
            env = Episode(source)
            for prev in trajectory[:index]:
                env.step(prev["chosen"])
            if (
                env.observation() != step["observation"]
                or env.step(step["rejected"]) >= step["reward"]
            ):
                raise ValueError("Invalid preference pair")
            out.write(
                json.dumps(
                    {"id": source["id"], "split": "train", "step": index, "trajectory": [step]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    info = {
        "generator": "shopping-env-v2",
        "seed": 42,
        "source": "synthetic",
        "per_family": per_family,
        "training_tasks": len(train),
        "test_tasks": len(rows) - len(train),
        "preferences": pairs,
        "files": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("train.jsonl", "test.jsonl", "preferences.jsonl")
        },
    }
    (folder / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--per-family", type=int, default=375)
    parser.add_argument("--pairs", type=int, default=1000)
    print(dataset(**vars(parser.parse_args())))
