"""QLoRA fine-tuning of a small instruct model to output the intent name.

The fine-tuned model needs no label list and no examples in its prompt, so its
prompt is ~40 tokens instead of ~1,000 for the prompted LLM. That is where the
cost and latency win comes from.

Torch, transformers, peft and bitsandbytes are imported lazily so the rest of
the package (and its tests) runs without a GPU.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

SYSTEM = "Classify the online-banking customer message into one intent. Reply with the intent name only."
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class QLoRAConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "outputs/qlora-qwen1.5b"
    load_in_4bit: bool = True  # False = plain LoRA on 16-bit weights (for the memory comparison)
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(LORA_TARGETS))
    learning_rate: float = 2e-4
    epochs: float = 2.0
    batch_size: int = 16
    grad_accum: int = 1
    warmup_ratio: float = 0.03
    max_len: int = 96
    gradient_checkpointing: bool = False  # short messages fit in T4 memory without it; ~30% faster off
    save_each_epoch: bool = True  # a stopped session keeps the last finished epoch
    k_per_class: int | None = None  # None = full training set; e.g. 10 for the data-efficiency curve
    seed: int = 0

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> QLoRAConfig:
        import yaml

        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


def prompt_text(tokenizer, text: str) -> str:
    """The generation prompt (everything before the answer)."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM}\nMessage: {text}\nIntent: "


def encode_example(tokenizer, text: str, label: str, max_len: int) -> dict:
    """Token ids with the prompt masked out of the loss (-100), so only the answer is learned."""
    prompt_ids = tokenizer(prompt_text(tokenizer, text), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None:
        answer_ids = [*answer_ids, eos]
    prompt_ids = prompt_ids[: max(0, max_len - len(answer_ids))]  # never truncate the answer
    ids = prompt_ids + answer_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prompt_ids) + answer_ids}


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]):
        import torch

        width = max(len(b["input_ids"]) for b in batch)

        def pad(key, value):
            return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch])

        return {
            "input_ids": pad("input_ids", self.pad_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", -100),
        }


def _compute_dtype():
    import torch

    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def load_base(model_name: str, load_in_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": _compute_dtype()}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_compute_dtype(),
        )
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tok


def train(cfg: QLoRAConfig, train_df, val_df) -> dict:
    """Fine-tune, save the adapter and return run metadata (time, memory, params)."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tok = load_base(cfg.base_model, cfg.load_in_4bit)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    def enc(df):
        return [encode_example(tok, t, lbl, cfg.max_len) for t, lbl in zip(df["text"], df["label"], strict=True)]

    train_ds, val_ds = enc(train_df), enc(val_df)

    bf16 = _compute_dtype() == torch.bfloat16
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup_ratio,  # transformers 5.x: a float < 1 is a ratio
        weight_decay=0.0,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch" if cfg.save_each_epoch else "no",
        save_total_limit=1,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
        report_to=[],
        seed=cfg.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=PadCollator(tok.pad_token_id)
    )
    ckpt_dir = out / "checkpoints"
    resume = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    minutes = (time.perf_counter() - start) / 60
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    meta = {
        "config": asdict(cfg),
        "train_examples": len(train_ds),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "train_minutes": round(minutes, 2),
        "train_loss": float(result.training_loss),
        "eval_loss": [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h],
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_finetuned(base_model: str, adapter_dir: str | Path, load_in_4bit: bool = True):
    from peft import PeftModel

    model, tok = load_base(base_model, load_in_4bit)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tok


def generate_labels(
    model, tok, texts: list[str], batch_size: int = 32, max_new_tokens: int = 16
) -> tuple[list[str], list[float]]:
    """Greedy decoding. Returns raw outputs and per-example latency in ms (batch time / batch size)."""
    import torch

    tok.padding_side = "left"
    outputs, ms = [], []
    device = next(model.parameters()).device
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        prompts = [prompt_text(tok, t) for t in chunk]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per = (time.perf_counter() - start) * 1000 / len(chunk)
        new = gen[:, batch["input_ids"].shape[1] :]
        outputs.extend(s.strip() for s in tok.batch_decode(new, skip_special_tokens=True))
        ms.extend([per] * len(chunk))
    return outputs, ms
