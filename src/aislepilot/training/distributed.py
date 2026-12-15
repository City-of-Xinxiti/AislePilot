"""Check CPU data-parallel updates and checkpoint recovery against one full batch."""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from aislepilot.training.environment import ACTIONS, generate
from aislepilot.training.lab import Policy, tokens


def batch():
    steps = [
        step for task in generate(8) if task["split"] == "train" for step in task["trajectory"]
    ][:128]
    return torch.tensor([tokens(s["observation"]) for s in steps]), torch.tensor(
        [ACTIONS.index(s["chosen"]) for s in steps]
    )


def train(rank, workers, init, folder, steps):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    features, targets = batch()
    start = time.perf_counter()
    model = Policy()
    if workers > 1:
        dist.init_process_group(
            "gloo", init_method=init, rank=rank, world_size=workers, timeout=timedelta(seconds=60)
        )
    try:
        replica = DistributedDataParallel(model) if workers > 1 else model
        optimizer = torch.optim.SGD(replica.parameters(), lr=0.05, momentum=0.9)
        x, y = features[rank::workers], targets[rank::workers]
        for step in range(steps):
            optimizer.zero_grad()
            loss = F.cross_entropy(replica(x), y)
            loss.backward()
            optimizer.step()
            if step + 1 == steps // 2:
                checkpoint = folder / f"step-{workers}.pt"
                if rank == 0:
                    torch.save(
                        dict(
                            step=step + 1,
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                        ),
                        checkpoint,
                    )
                if workers > 1:
                    dist.barrier()
                record = torch.load(checkpoint, weights_only=True)
                model.load_state_dict(record["model"])
                optimizer.load_state_dict(record["optimizer"])
        if rank == 0:
            torch.save(
                dict(seconds=time.perf_counter() - start, model=model.state_dict()),
                folder / f"final-{workers}.pt",
            )
    finally:
        if workers > 1:
            dist.destroy_process_group()


def run(folder, steps=20):
    folder.mkdir(exist_ok=True, parents=True)
    train(0, 1, None, folder, steps)
    with TemporaryDirectory() as tmp:
        init = (Path(tmp) / "init").resolve().as_uri()
        mp.spawn(train, args=(2, init, folder, steps), nprocs=2)
    one, two = [torch.load(folder / f"final-{n}.pt", weights_only=True) for n in (1, 2)]
    torch.testing.assert_close(one["model"], two["model"], rtol=1e-4, atol=1e-5)
    diff = max(float((v - two["model"][key]).abs().max()) for key, v in one["model"].items())
    stats = dict(
        steps=steps,
        batch_size=128,
        max_diff=diff,
        single_seconds=one["seconds"],
        ddp_seconds=two["seconds"],
    )
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(run(args.folder))
