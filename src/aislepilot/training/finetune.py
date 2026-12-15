"""Train an offline action selector with local Hugging Face Qwen weights."""

import argparse
import json
import random
import time
from pathlib import Path

from aislepilot.evaluation.capture import load
from aislepilot.training.environment import ACTIONS


def action_prompt(observation):
    return [
        {
            "role": "system",
            "content": "根据购物状态选择下一步工具，输出动作名称。可选动作 " + ", ".join(ACTIONS),
        },
        {"role": "user", "content": json.dumps(observation, ensure_ascii=False)},
    ]


def samples(file, split):
    for row in load(file):
        if row["split"] != split:
            raise ValueError("Unexpected dataset split")
        for step in row["trajectory"]:
            messages = (
                step["messages"] if "messages" in step else action_prompt(step["observation"])
            )
            yield messages, step["chosen"], step["rejected"]


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    started = time.perf_counter()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        print("cuda", torch.cuda.get_device_name(), torch.cuda.mem_get_info(), flush=True)
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        raise ValueError("Expected local Qwen checkpoint directory")
    if args.qlora and not torch.cuda.is_available():
        raise ValueError("QLoRA requires CUDA")
    options = {
        "local_files_only": True,
        "device_map": {"": 0 if torch.cuda.is_available() else "cpu"},
    }
    if torch.cuda.is_available():
        options["dtype"] = torch.bfloat16
    if args.qlora:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, **options)
    base.config.use_cache = False
    if args.qlora:
        base = prepare_model_for_kbit_training(base)
        for layer in [base.get_input_embeddings(), base.get_output_embeddings()]:
            layer.to(torch.bfloat16)
    if args.sft:
        model = PeftModel.from_pretrained(base, str(args.sft), is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
            ),
        )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-6 if args.sft else 1e-4
    )

    def sequence(messages, answer):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = torch.tensor([prefix + target], device=model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.qlora):
            logits = model(input_ids=ids, logits_to_keep=len(target) + 1).logits[0, :-1]
        return -F.cross_entropy(logits.float(), ids[0, -len(target) :], reduction="sum")

    def margin(row):
        messages, chosen, rejected = row
        return sequence(messages, chosen) - sequence(messages, rejected)

    pairs = args.data / "preferences.jsonl"
    file = pairs if args.sft and pairs.exists() else args.data / "train.jsonl"
    rows = list(samples(file, "train"))
    random.Random(42).shuffle(rows)
    rows = rows[: args.steps]
    if not rows:
        raise ValueError("Empty train split")
    heldout = list(samples(args.data / "test.jsonl", "test"))
    random.Random(43).shuffle(heldout)
    heldout = heldout[: getattr(args, "eval_steps", None)]
    if not heldout:
        raise ValueError("Empty evaluation split")
    model.eval()
    with torch.no_grad():
        before = [margin(r).item() for r in heldout]
        print("initial accuracy", sum(v > 0 for v in before) / len(before), flush=True)
        reference = [margin(r).item() for r in rows] if args.sft else []
    model.train()
    losses = []
    for i, row in enumerate(rows):
        optimizer.zero_grad()
        loss = (
            -F.logsigmoid(0.1 * (margin(row) - reference[i]))
            if args.sft
            else -sequence(row[0], row[1])
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if i == 0 or (i + 1) % 25 == 0:
            print(
                "step",
                i + 1,
                "loss",
                round(losses[-1], 5),
                "seconds",
                round(time.perf_counter() - started, 2),
                flush=True,
            )
    model.eval()
    with torch.no_grad():
        scores = [margin(r).item() for r in heldout]
    model.save_pretrained(args.output)
    metrics = {
        "checkpoint": str(args.model),
        "objective": "DPO" if args.sft else "SFT",
        "steps": len(rows),
        "qlora": args.qlora,
        "training_file": file.name,
        "eval_pairs": len(heldout),
        "seconds": round(time.perf_counter() - started, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20)
        if torch.cuda.is_available()
        else None,
        "initial_pair_accuracy": sum(v > 0 for v in before) / len(before),
        "mean_loss": sum(losses) / len(losses),
        "heldout_pair_accuracy": sum(v > 0 for v in scores) / len(scores),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--sft", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--qlora", action="store_true")
    p.add_argument("--eval-steps", type=int)
    args = p.parse_args()
    if (
        args.steps < 1
        or args.output.exists()
        or (args.eval_steps is not None and args.eval_steps < 1)
    ):
        p.error("Choose a positive step count and a new output directory")
    train(args)
