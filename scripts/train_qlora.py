"""Fine-tune with QLoRA (Kaggle T4 / any CUDA GPU).

python scripts/train_qlora.py --config configs/qlora_qwen1.5b.yaml
python scripts/train_qlora.py --config configs/qlora_qwen1.5b.yaml --k-per-class 10 --output-dir outputs/qlora-k10
python scripts/train_qlora.py --config configs/qlora_qwen1.5b.yaml --no-4bit --output-dir outputs/lora16
"""

from __future__ import annotations

import os

# Kaggle "T4 x2" sessions expose two GPUs; Trainer would wrap the 4-bit model in
# DataParallel, which copies it every step and is several times slower. Use one.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json

from intentlab.data import load_split, per_class_sample, train_val_split
from intentlab.sft import QLoRAConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--k-per-class", type=int)
    ap.add_argument("--output-dir")
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--no-4bit", action="store_true", help="plain LoRA on 16-bit weights")
    args = ap.parse_args()

    cfg = QLoRAConfig.from_yaml(
        args.config, k_per_class=args.k_per_class, output_dir=args.output_dir, epochs=args.epochs
    )
    if args.no_4bit:
        cfg.load_in_4bit = False

    train_df, val_df = train_val_split(load_split("train"), val_per_class=3, seed=cfg.seed)
    train_df = per_class_sample(train_df, cfg.k_per_class, seed=cfg.seed)
    print(f"training on {len(train_df):,} messages, validating on {len(val_df)}")
    meta = train(cfg, train_df, val_df)
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
