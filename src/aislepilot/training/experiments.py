"""Causal action prediction, distillation, weight compression and RL repeats."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from aislepilot.training.environment import ACTIONS, Episode, export
from aislepilot.training.lab import batch, score, table_rl, tokens


class CausalPolicy(nn.Module):
    """A state prefix of five tokens predicts the next action token."""

    def __init__(self, width=32, depth=2):
        super().__init__()
        self.emb = nn.Embedding(16 + len(ACTIONS), width)
        self.positions = nn.Embedding(6, width)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    2,
                    width * 2,
                    dropout=0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16 + len(ACTIONS)))

    def forward(self, x):
        length = x.size(1)
        mask = torch.ones((length, length), device=x.device, dtype=torch.bool).triu(1)
        h = self.emb(x) + self.positions(torch.arange(length, device=x.device))
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.out(h)

    def logits(self, x):
        return self(x)[:, -1, 16:]


def pack(weights):
    packed = {}
    for name, t in weights.items():
        scale = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
        packed[name] = ((t / scale).round().to(torch.int8), scale)
    return packed


def unpack(packed):
    return {name: x.float() * scale for name, (x, scale) in packed.items()}


@torch.no_grad()
def evaluate(model, test):
    model.eval()

    def predict(envs):
        return model.logits(batch(envs)).argmax(1).tolist()

    result = score(predict, test)
    for n in (1, 32):
        state = batch([Episode(t) for t in test[:n]])
        model.logits(state)
        start = time.perf_counter()
        for _ in range(50):
            model.logits(state)
        result[f"batch_{n}_us_per_state"] = round((time.perf_counter() - start) * 1e6 / (50 * n), 2)
    return result


def train(model, x, y, teacher=None):
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    curve = []
    if teacher is not None:
        with torch.no_grad():
            targets = F.softmax(teacher.logits(x) / 2, dim=-1)
    for step in range(160):
        ids = torch.randint(len(y), (64,))
        pred = model(x[ids])[:, -1]
        loss = F.cross_entropy(pred, y[ids] + 16)
        if teacher is not None:
            soft = F.kl_div(
                F.log_softmax(pred[:, 16:] / 2, dim=-1), targets[ids], reduction="batchmean"
            )
            loss = 0.5 * loss + 0.5 * 4 * soft
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (0, 39, 79, 119, 159):
            curve.append(round(loss.item(), 6))
    return curve


def run(folder, seeds):
    torch.set_num_threads(2)
    torch.manual_seed(seeds[0])
    data = export(folder)
    training = [t for t in data if t["split"] == "train"]
    test = [t for t in data if t["split"] == "test"]
    steps = [r for task in training for r in task["trajectory"]]
    x = torch.tensor([tokens(r["observation"]) for r in steps])
    y = torch.tensor([ACTIONS.index(r["chosen"]) for r in steps])
    teacher = CausalPolicy()
    extended = torch.cat((x[:4], y[:4, None] + 16), dim=1)
    with torch.no_grad():
        torch.testing.assert_close(teacher(x[:4]), teacher(extended)[:, :-1], atol=1e-5, rtol=1e-5)
    results = {"causal_mask": True, "seeds": seeds}
    student = CausalPolicy(12, 1)
    for name, net in [("teacher", teacher), ("distilled", student)]:
        curve = train(net, x, y, teacher if net is student else None)
        path = folder / f"{name}.pt"
        torch.save(net.state_dict(), path)
        restored = CausalPolicy(12, 1) if net is student else CausalPolicy()
        restored.load_state_dict(torch.load(path, weights_only=True))
        torch.testing.assert_close(net(x[:16]), restored(x[:16]))
        results[name] = dict(loss=curve, bytes=path.stat().st_size, **evaluate(restored, test))
    path = folder / "student-int8.pt"
    torch.save(pack(student.state_dict()), path)
    student.load_state_dict(unpack(torch.load(path, weights_only=True)))
    results["int8_storage"] = dict(bytes=path.stat().st_size, **evaluate(student, test))
    repeats = []
    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        repeats.append(table_rl(training, test))
    results["runs"] = repeats
    results["rl"] = {}
    for method in repeats[0]:
        returns = [r[method]["mean_return"] for r in repeats]
        successes = [r[method]["completed"] for r in repeats]
        results["rl"][method] = dict(
            completed=successes,
            mean_return=statistics.mean(returns),
            return_sd=statistics.pstdev(returns),
        )
    (folder / "experiments.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    print(run(args.folder, args.seeds)["rl"])
