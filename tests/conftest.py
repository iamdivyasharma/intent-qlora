from __future__ import annotations

import pandas as pd
import pytest

LABELS = ["card_arrival", "exchange_rate", "lost_or_stolen_card"]
ROWS = [
    ("I am still waiting on my card", "card_arrival"),
    ("When will my new card arrive", "card_arrival"),
    ("My card has not come yet", "card_arrival"),
    ("Card still not delivered after two weeks", "card_arrival"),
    ("What exchange rate do you use", "exchange_rate"),
    ("How is the euro to dollar rate calculated", "exchange_rate"),
    ("Is the exchange rate fair", "exchange_rate"),
    ("Exchange rate for pounds today", "exchange_rate"),
    ("Someone stole my card", "lost_or_stolen_card"),
    ("I lost my card yesterday", "lost_or_stolen_card"),
    ("My card was stolen, block it", "lost_or_stolen_card"),
    ("Can't find my card anywhere", "lost_or_stolen_card"),
]


@pytest.fixture
def data_dir(tmp_path):
    df = pd.DataFrame(ROWS, columns=["text", "category"])
    df.to_csv(tmp_path / "train.csv", index=False)
    df.iloc[::2].to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


@pytest.fixture
def tiny_tokenizer():
    """A small word-level tokenizer built offline (no downloads)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    corpus = (
        [t for t, _ in ROWS]
        + LABELS
        + [
            "Classify the online-banking customer message into one intent. "
            "Reply with the intent name only. Message: Intent:"
        ]
    )
    tok.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[EOS]"]))
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
