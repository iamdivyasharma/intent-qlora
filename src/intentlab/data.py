"""Banking77 loading and sampling.

Banking77 (Casanueva et al., 2020): 13,083 real online-banking customer
messages labelled with 77 fine-grained intents. Official split: 10,003 train,
3,080 test. Downloaded from the authors' GitHub repo and cached locally.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DATA_DIR = Path("data")


def download(data_dir: Path = DATA_DIR) -> Path:
    """Fetch train.csv and test.csv once; return the directory."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        path = data_dir / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{name}.csv", path)
    return data_dir


def load_split(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return a DataFrame with columns text, label."""
    if name not in {"train", "test"}:
        raise ValueError(f"unknown split {name!r}")
    download(data_dir)
    df = pd.read_csv(data_dir / f"{name}.csv")
    df = df.rename(columns={"category": "label"})
    df["text"] = df["text"].astype(str).str.strip()
    return df[["text", "label"]].reset_index(drop=True)


def label_names(df: pd.DataFrame) -> list[str]:
    return sorted(df["label"].unique().tolist())


def per_class_sample(df: pd.DataFrame, k: int | None, seed: int = 0) -> pd.DataFrame:
    """Up to k examples per intent (k=None keeps everything)."""
    if k is None:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    parts = [g.sample(n=min(k, len(g)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def train_val_split(df: pd.DataFrame, val_per_class: int = 3, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a few examples per intent for validation; test stays untouched."""
    val = per_class_sample(df, val_per_class, seed=seed)
    key = set(zip(val["text"], val["label"], strict=True))
    mask = [(t, lbl) not in key for t, lbl in zip(df["text"], df["label"], strict=True)]
    return df[mask].reset_index(drop=True), val


def stratified_subset(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """A smaller test subset with the same label mix (for slow local LLM runs).

    Keeps the original index, so every approach is scored on the same messages.
    """
    if n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sort_index()
