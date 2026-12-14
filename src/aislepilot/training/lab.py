"""Small CPU Transformer and episodic policy experiments with a shared held-out suite."""

import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from aislepilot.training.environment import ACTIONS, Episode, export


def tokens(obs):
    items = obs["candidates"]
    return [
        int(bool(obs["currency"])),
        2 if items is None else 3 + len(items),
        7 + int(bool(items) and "compatible" in items[0]),
        9 + int(obs["verified"]),
        11 + min(4, obs["budget"] // 100),
    ]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 24)
        self.encoder = nn.TransformerEncoderLayer(24, 2, 48, dropout=0, batch_first=True)
        self.base = nn.Linear(24, len(ACTIONS))
        self.down = nn.Linear(24, 4, bias=False)
        self.up = nn.Linear(4, len(ACTIONS), bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        h = self.encoder(self.embedding(x)).mean(1)
        return self.base(h) + self.up(self.down(h))


def score(actor, tasks):
    episodes = [Episode(t) for t in tasks]
    counts = 0
    total = 0
    for _ in range(7):
        live = [env for env in episodes if not env.done]
        if not live:
            break
        actions = actor(live)
        for env, a in zip(live, actions, strict=True):
            reward = env.step(ACTIONS[a])
            total += reward
            counts += int(reward == 1)
    return {
        "completed": counts,
        "n": len(tasks),
        "mean_return": round(total / len(tasks), 4),
        "mean_steps": sum(env.steps for env in episodes) / len(tasks),
    }


def batch(envs):
    return torch.tensor([tokens(e.observation()) for e in envs])


def train(data, folder):
    rows = [r for t in data if t["split"] == "train" for r in t["trajectory"]]
    test = [t for t in data if t["split"] == "test"]
    x = torch.tensor([tokens(r["observation"]) for r in rows])
    y = torch.tensor([ACTIONS.index(r["chosen"]) for r in rows])
    z = torch.tensor([ACTIONS.index(r["rejected"]) for r in rows])
    model = Policy()

    def measure(net):
        with torch.no_grad():
            return score(lambda envs: net(batch(envs)).argmax(-1).tolist(), test)

    stats = {"untrained": measure(model)}
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    for _ in range(100):
        idx = torch.randint(len(rows), (128,))
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    stats["sft"] = measure(model)
    reference = copy.deepcopy(model).requires_grad_(False)
    torch.save(model.state_dict(), folder / "sft.pt")
    reward = Policy()
    for net, mode in [(reward, "reward"), (model, "dpo")]:
        if mode == "dpo":
            net.requires_grad_(False)
            net.up.requires_grad_(True)
            net.down.requires_grad_(True)
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.008)
        for _ in range(60):
            idx = torch.randint(len(rows), (128,))
            logits = net(x[idx])
            if mode == "dpo":
                logits = 0.2 * (logits - reference(x[idx]))
            loss = -F.logsigmoid(
                logits.gather(1, y[idx, None]) - logits.gather(1, z[idx, None])
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        stats[mode] = measure(net)
        torch.save(net.state_dict(), folder / f"{mode}.pt")

    def team(envs):
        # The reward model arbitrates SFT and preference-policy proposals.
        with torch.no_grad():
            features = batch(envs)
            proposals = torch.stack([net(features).argmax(1) for net in (reference, model)], 1)
            selected = reward(features).gather(1, proposals).argmax(1)
            return proposals.gather(1, selected[:, None]).flatten().tolist()

    stats["two_policies_with_reviewer"] = score(team, test)
    return stats


def table_rl(train, test):
    states = sorted({tuple(tokens(r["observation"])) for t in train for r in t["trajectory"]})
    ids = {s: i for i, s in enumerate(states)}

    def index(e):
        return ids.get(tuple(tokens(e.observation())), len(ids))

    q = torch.zeros(len(ids) + 1, len(ACTIONS))
    for _ in range(4000):
        env = Episode(random.choice(train))
        while not env.done:
            s = index(env)
            a = random.randrange(len(ACTIONS)) if random.random() < 0.25 else int(q[s].argmax())
            r = env.step(ACTIONS[a])
            target = r + (0 if env.done else 0.95 * q[index(env)].max().item())
            q[s, a] += 0.25 * (target - q[s, a])
    stats = {"q_learning": score(lambda envs: [int(q[index(e)].argmax()) for e in envs], test)}
    for method in ("reinforce", "actor_critic", "ppo", "grpo"):
        policy = nn.Parameter(torch.zeros_like(q))
        critic = nn.Parameter(torch.zeros(len(ids) + 1))
        opt = torch.optim.Adam([policy, critic], lr=0.14)
        for _ in range(120):
            records = []
            for task in random.choices(train, k=8):
                group = []
                for _ in range(4):
                    env = Episode(task)
                    trajectory = []
                    while not env.done:
                        s = index(env)
                        a = random.choices(
                            range(len(ACTIONS)), weights=policy[s].detach().softmax(0).tolist()
                        )[0]
                        trajectory.append((s, a, env.step(ACTIONS[a])))
                    group.append(trajectory)
                returns = torch.tensor([sum(v for _, _, v in t) for t in group])
                relative = (returns - returns.mean()) / (returns.std() + 1e-5)
                for j, trajectory in enumerate(group):
                    future = adv = next_value = 0.0
                    for s, a, r in reversed(trajectory):
                        value = critic[s].item()
                        future = r + 0.95 * future
                        adv = r + 0.95 * next_value - value + 0.95 * 0.95 * adv
                        next_value = value
                        weight = {
                            "reinforce": future,
                            "actor_critic": future - value,
                            "ppo": adv,
                            "grpo": relative[j].item(),
                        }[method]
                        records.append((s, a, weight, future))
            state, action, weight, target = torch.tensor(records).T
            state = state.long()
            action = action.long()
            old = policy.detach()[state].log_softmax(1).gather(1, action[:, None]).flatten()
            clipped = method in ("ppo", "grpo")
            for _ in range(3 if clipped else 1):
                logp = policy[state].log_softmax(1).gather(1, action[:, None]).flatten()
                ratio = (logp - old).exp()
                loss = (
                    -torch.minimum(weight * ratio, weight * ratio.clamp(0.8, 1.2)).mean()
                    if clipped
                    else -(weight * logp).mean()
                )
                if method in ("ppo", "actor_critic"):
                    loss = loss + 0.5 * F.mse_loss(critic[state], target)
                opt.zero_grad()
                loss.backward()
                opt.step()
        stats[method] = score(
            lambda envs, net=policy: [int(net[index(e)].argmax()) for e in envs], test
        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    data = export(args.folder)
    stats = train(data, args.folder)
    stats.update(table_rl(data[:800], data[800:]))
    stats["random"] = score(
        lambda envs: random.choices(range(len(ACTIONS)), k=len(envs)), data[800:]
    )
    (args.folder / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats)
