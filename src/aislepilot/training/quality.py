"""Separate development corrections from validation and the sealed shopping split."""

import json
import sys
from pathlib import Path

from aislepilot.training.corrections import trajectories


def example(kind, question, chosen, rejected):
    return {
        "messages": [{"role": "system", "content": kind}, {"role": "user", "content": question}],
        "chosen": chosen,
        "rejected": rejected,
    }


def export(baseline, out):
    out.mkdir(exist_ok=True, parents=True)
    data = json.loads(baseline.read_text(encoding="utf8"))
    for split, label in [("dev", "train"), ("validation", "test")]:
        examples = []
        for row in data:
            if row["split"] != split:
                continue
            for idx, key in row["failures"]:
                t = row["turns"][idx]
                if key == "condition":
                    attr, kind = t["condition"]
                    step = example(
                        "提取属性变化，输出属性和动作",
                        t["text"],
                        attr + " " + ("remove" if kind == "absent" else kind),
                        attr + " prefer",
                    )
                elif key == "usage":
                    step = example("提取使用场景", t["text"], t["usage"], "未知")
                elif key == "price":
                    step = example("提取预算上限", t["text"], str(t["price"]), "未知")
                else:
                    continue
                examples.append({"id": row["id"], "split": label, "trajectory": [step]})
        if label == "train":
            examples.extend(trajectories())
        evidence = (
            [
                ("Wireless headphones", "蓝牙", "未知"),
                ("USB microphone", "USB", "支持"),
                ("No Bluetooth", "蓝牙", "排除"),
                ("Earbuds", "重量4克", "未知"),
            ]
            if label == "train"
            else [
                ("Wired microphone", "重量5克", "未知"),
                ("Without USB", "USB", "排除"),
                ("Bluetooth headphones", "蓝牙", "支持"),
            ]
        )
        for i, (source, claim, result) in enumerate(evidence):
            examples.append(
                dict(
                    id=f"evidence-{label}-{i}",
                    split=label,
                    trajectory=[
                        example(
                            "核对属性",
                            source + " / " + claim,
                            result,
                            "支持" if result != "支持" else "未知",
                        )
                    ],
                )
            )
        with (out / f"{label}.jsonl").open("w", encoding="utf8") as f:
            for item in examples:
                print(json.dumps(item, ensure_ascii=False), file=f)
        print(label, len(examples))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
