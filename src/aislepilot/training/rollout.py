"""Evaluate generated actions on held-out multi-step shopping episodes."""

import argparse
import json
import random
import time
from pathlib import Path

from aislepilot.evaluation.capture import load
from aislepilot.training.environment import ACTIONS, Episode
from aislepilot.training.finetune import action_prompt


def evaluate(tasks, predict):
    success = valid = steps = correct = 0
    failures = []
    envs = [Episode(t) for t in tasks]
    for _ in range(7):
        current = [env for env in envs if not env.done]
        if not current:
            break
        answers = predict([env.observation() for env in current])
        for env, action in zip(current, answers, strict=True):
            steps += 1
            target = env.expert()
            valid += action in ACTIONS
            correct += action == target
            if action not in ACTIONS:
                env.done = True
                reward = -1
            else:
                reward = env.step(action)
            if reward == 1:
                success += 1
            elif env.done:
                failures.append({"task": env.task["id"], "expected": target, "got": action})
    return {
        "tasks": len(tasks),
        "completed": success,
        "steps": steps,
        "valid": valid,
        "correct": correct,
        "failures": failures,
    }


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rng = random.Random(args.seed)
    tasks = list(load(args.data / "test.jsonl"))
    if not tasks or any(t["split"] != "test" for t in tasks):
        raise ValueError("Expected held-out episodes")
    tasks = rng.sample(tasks, min(args.limit, len(tasks)))
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = {}
    if args.qlora:
        if not torch.cuda.is_available():
            raise ValueError("NF4 requires CUDA")
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype="auto" if torch.cuda.is_available() else torch.float32,
        device_map={"": 0 if torch.cuda.is_available() else "cpu"},
        **options,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(
            model, str(args.adapter), is_trainable=False, local_files_only=True
        )
    model.eval()

    @torch.inference_mode()
    def predict(observations):
        for start in range(0, len(observations), args.batch):
            prompts = [
                tokenizer.apply_chat_template(
                    action_prompt(row),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in observations[start : start + args.batch]
            ]
            inputs = tokenizer(
                prompts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(model.device)
            ids = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
            for answer in tokenizer.batch_decode(
                ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            ):
                yield answer.strip()

    start = time.perf_counter()
    result = evaluate(tasks, predict)
    result["nf4"] = args.qlora
    result.update(
        seed=args.seed, adapter=str(args.adapter), seconds=round(time.perf_counter() - start, 2)
    )
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print({k: v for k, v in result.items() if k != "failures"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--qlora", action="store_true")
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    if min(args.limit, args.batch) < 1:
        p.error("Choose positive task and batch counts")
    run(args)
