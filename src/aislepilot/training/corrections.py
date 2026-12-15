"""Additional training-only action trajectories derived from shopping failures."""

import json
import sys
from pathlib import Path

from aislepilot.training.environment import Episode

SCENARIOS = [
    ("找一副带话筒的游戏耳麦", "headset", "standalone microphone"),
    ("通勤不戴头戴耳机", "in-ear headphones", "on-ear headphones"),
    ("再换一组耳机，别重复", "new earbuds", "already shown earbuds"),
    ("要耳塞，别给我配件", "earbuds", "charging case"),
    ("话筒不考虑无线的", "wired microphone", "wireless microphone"),
    ("请找耳机，排除错误分类", "earphones", "violin"),
]


def trajectories():
    for i, (request, yes, no) in enumerate(SCENARIOS):
        for j in range(8):
            amount = 40 + j * 10
            task = dict(
                id=f"quality-{i}-{j}",
                split="train",
                budget=amount,
                ask=bool(j % 2),
                text=request + f"，预算{amount}" + ("" if j % 2 else "美元"),
                partial=bool(j & 2),
                catalog=[
                    dict(id=1, title=no, compatible=False, price=amount - 5),
                    dict(id=2, title=yes, compatible=True, price=amount + (1 if j & 4 else -1)),
                ],
            )
            if j % 3:
                task["catalog"].reverse()
            env = Episode(task)
            steps = []
            while not env.done:
                action = env.expert()
                steps.append(
                    dict(
                        observation=env.observation(),
                        chosen=action,
                        rejected="recommend" if action != "recommend" else "empty",
                        reward=env.step(action),
                    )
                )
            if steps[-1]["reward"] != 1:
                raise ValueError(task["id"])
            yield dict(**task, trajectory=steps)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", encoding="utf8") as f:
        for row in trajectories():
            print(json.dumps(row, ensure_ascii=False), file=f)
