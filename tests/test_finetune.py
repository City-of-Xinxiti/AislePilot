"""Exercise the adapter lifecycle on a local, randomly initialized Qwen3 network."""

import json
from types import SimpleNamespace

import pytest

from aislepilot.training.environment import ACTIONS, generate
from aislepilot.training.finetune import train


def test_local_adapter_round_trip(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.manual_seed(42)
    vocabulary = ["<pad>", "<unk>", "<eos>", *ACTIONS]
    core = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocabulary)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template="{% for m in messages %}{{m.role}} {{m.content}} {% endfor %}assistant ",
    )
    model = tmp_path / "base"
    tokenizer.save_pretrained(model)
    config = transformers.Qwen3Config(
        vocab_size=len(vocabulary),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    transformers.Qwen3ForCausalLM(config).save_pretrained(model)
    rows = list(generate())
    for split in ("train", "test"):
        row = next(r for r in rows if r["split"] == split)
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    for objective in ("SFT", "DPO"):
        output = tmp_path / objective
        train(
            SimpleNamespace(
                model=model,
                data=tmp_path,
                output=output,
                steps=2,
                qlora=False,
                sft=tmp_path / "SFT" if objective == "DPO" else None,
            )
        )
        result = json.loads((output / "metrics.json").read_text(encoding="utf8"))
        assert result["objective"] == objective and result["steps"] == 2
        assert result["mean_loss"] > 0
        assert 0 <= result["heldout_pair_accuracy"] <= 1
        assert (output / "adapter_model.safetensors").is_file()
