from __future__ import annotations

import pytest

from intentlab.sft import QLoRAConfig, encode_example, prompt_text


def test_answer_only_loss(tiny_tokenizer):
    ex = encode_example(tiny_tokenizer, "I lost my card yesterday", "lost_or_stolen_card", max_len=96)
    answer = [t for t in ex["labels"] if t != -100]
    assert tiny_tokenizer.decode(answer[:-1]) == "lost_or_stolen_card"
    assert answer[-1] == tiny_tokenizer.eos_token_id
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])
    assert ex["input_ids"][-len(answer) :] == answer


def test_truncation_keeps_answer(tiny_tokenizer):
    ex = encode_example(tiny_tokenizer, "card " * 200, "card_arrival", max_len=10)
    assert len(ex["input_ids"]) == 10
    assert [t for t in ex["labels"] if t != -100][-1] == tiny_tokenizer.eos_token_id


def test_prompt_without_chat_template(tiny_tokenizer):
    assert prompt_text(tiny_tokenizer, "hi").endswith("Intent: ")


def test_config_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("base_model: x\nepochs: 1\n")
    cfg = QLoRAConfig.from_yaml(p, k_per_class=10, output_dir=None)
    assert cfg.base_model == "x" and cfg.epochs == 1 and cfg.k_per_class == 10
    assert cfg.output_dir == "outputs/qlora-qwen1.5b" and "down_proj" in cfg.target_modules


def test_collator_pads():
    torch = pytest.importorskip("torch")
    from intentlab.sft import PadCollator

    batch = PadCollator(0)(
        [
            {"input_ids": [5, 6], "attention_mask": [1, 1], "labels": [-100, 6]},
            {"input_ids": [7], "attention_mask": [1], "labels": [7]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6], [7, 0]]
    assert batch["labels"].tolist() == [[-100, 6], [7, -100]]
    assert batch["input_ids"].dtype == torch.long
