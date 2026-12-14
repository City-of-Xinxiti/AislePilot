"""Train an offline action selector with local Hugging Face Qwen weights."""

import argparse
import json
import random
from pathlib import Path

from aislepilot.evaluation.capture import load
from aislepilot.training.environment import ACTIONS


def samples(file, split):
    for row in load(file):
        if row["split"] != split:
            raise ValueError("Unexpected dataset split")
        for step in row["trajectory"]:
            messages = [
                {
                    "role": "system",
                    "content": "根据购物状态选择下一步工具，输出动作名称。可选动作 "
                    + ", ".join(ACTIONS),
                },
                {"role": "user", "content": json.dumps(step["observation"], ensure_ascii=False)},
            ]
            yield messages, step["chosen"], step["rejected"]


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(42)
    if not args.model.is_dir() or not (args.model / "config.json").is_file():
        raise ValueError("Expected local Qwen checkpoint directory")
    if args.qlora and not torch.cuda.is_available():
        raise ValueError("QLoRA requires CUDA")
    options = {
        "local_files_only": True,
        "device_map": {"": 0 if torch.cuda.is_available() else "cpu"},
    }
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
        labels = ids.clone()
        labels[:, : len(prefix)] = -100
        return -model(input_ids=ids, labels=labels).loss * len(target)

    def margin(row):
        messages, chosen, rejected = row
        return sequence(messages, chosen) - sequence(messages, rejected)

    rows = list(samples(args.data / "train.jsonl", "train"))
    random.Random(42).shuffle(rows)
    rows = rows[: args.steps]
    if not rows:
        raise ValueError("Empty train split")
    model.eval()
    with torch.no_grad():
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
    model.eval()
    with torch.no_grad():
        scores = [margin(r).item() for r in samples(args.data / "test.jsonl", "test")]
    model.save_pretrained(args.output)
    metrics = {
        "checkpoint": str(args.model),
        "objective": "DPO" if args.sft else "SFT",
        "steps": len(rows),
        "qlora": args.qlora,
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
    args = p.parse_args()
    if args.steps < 1 or args.output.exists():
        p.error("Choose a positive step count and a new output directory")
    train(args)
