# intent-qlora

**When is fine-tuning a small model worth it?** This repo answers that on a real
task: routing online-banking customer messages to one of 77 intents
([Banking77](https://arxiv.org/abs/2003.04807), 10,003 train / 3,080 test).

Three approaches, scored on the same test messages:

| | Approach | Training | Prompt |
| --- | --- | --- | --- |
| 1 | **Classic baseline**: TF-IDF (word + char n-grams) + logistic regression | 30 s on CPU | — |
| 2 | **Prompted LLM**, no training: all 77 intents in the prompt + 10 retrieved similar examples, answer constrained to the label set with a JSON schema | none | ~1,000 tokens |
| 3 | **QLoRA fine-tune** of Qwen2.5-1.5B / 0.5B (4-bit NF4 base, LoRA r=16 on all linear layers, loss on the answer only) | Kaggle T4 | ~40 tokens |

## Results

All runs scored on the same Banking77 test messages (`python scripts/compare.py`).

| Approach | Accuracy | Macro-F1 | Invalid labels | ms / message | Training |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | **0.913** | **0.914** | 0% | 0.07 (CPU) | 10,003 msgs, 28 s CPU |
| Prompted Qwen2.5-3B (Ollama, laptop RTX 3050), knn-10 | _run me_ | | | | none |
| QLoRA Qwen2.5-1.5B, full data | _run me_ | | | | |
| QLoRA Qwen2.5-1.5B, 10 per intent | _run me_ | | | | |
| QLoRA Qwen2.5-0.5B, full data | _run me_ | | | | |
| LoRA 16-bit Qwen2.5-1.5B (memory comparison) | _run me_ | | | | |

For reference, the dataset paper reports fine-tuned BERT at about 93% accuracy on the full data.

### Data efficiency (baseline, mean of 3 samples)

| Examples per intent | Training messages | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 5 | 385 | 0.646 | 0.644 |
| 10 | 770 | 0.745 | 0.744 |
| 25 | 1,925 | 0.841 | 0.841 |
| 50 | 3,826 | 0.884 | 0.884 |
| all | 10,003 | 0.913 | 0.914 |

The classic model needs thousands of labels. The question the fine-tune answers is
how much of that gap a pretrained model closes with 10 per intent.

### Where the baseline fails

Its errors cluster in intents that differ by one idea, not by vocabulary:
`verify_my_identity` vs `why_verify_identity` vs `unable_to_verify_identity`,
`pending_top_up` vs `top_up_failed`, `virtual_card_not_working` vs
`get_disposable_virtual_card`. Word overlap can't separate "how do I", "why must I"
and "I can't". That is exactly where a language model should help, and the
per-class F1 in `results/*/metrics.json` shows whether it does.

## Design decisions

- **One test set, one scorer.** Every run saves its predictions; `compare.py`
  scores all runs on the messages they share, so a 300-message laptop run and a
  full GPU run are never compared on different data.
- **Invalid labels count as wrong.** A generative model can answer with a label
  that doesn't exist; the table reports how often (exact match, then a close
  match is accepted and logged as fuzzy).
- **Constrained decoding for the prompted LLM.** The JSON schema `enum` restricts
  the answer to the 77 labels; if the server doesn't support it, the client falls
  back to parsing once and stops retrying.
- **Loss on the answer only.** Prompt tokens are masked (-100), so the fine-tune
  learns the mapping, not to reproduce the instruction.
- **QLoRA vs LoRA.** Step 6 of the notebook trains the same adapter on 16-bit
  weights to measure what 4-bit quantization saves in GPU memory and costs in
  accuracy.
- **Resumable local runs.** Laptop LLM runs log each prediction to JSONL and pick
  up where they stopped.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                       # 21 tests, no GPU needed
python scripts/run_baseline.py  # downloads Banking77 from GitHub, ~2 min
```

**Prompted LLM on your laptop** (Ollama, Windows cmd):

```bat
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
set OPENAI_MODEL=qwen2.5:3b-instruct-q4_K_M
python scripts/run_prompting.py --mode knn --n 300
```

**Fine-tuning** on a free Kaggle T4: open `notebooks/kaggle_qlora.ipynb`, set
Accelerator = GPU T4 x1 and Internet = on, and run all cells. It trains and scores
every fine-tuned row of the table and zips the results.

## Layout

```
src/intentlab/
  data.py        Banking77 download, per-intent sampling, stratified subsets
  baseline.py    TF-IDF + logistic regression
  prompting.py   prompted classifier, retrieval of similar examples, label parsing
  sft.py         QLoRA config, answer-only encoding, training, batched inference
  metrics.py     accuracy, macro-F1, invalid rate, confusions, latency
  results.py     save runs, compare on common messages
scripts/         run_baseline, run_prompting, train_qlora, eval_qlora, compare
configs/         QLoRA settings for Qwen2.5-1.5B and 0.5B
notebooks/       Kaggle notebook
```

## License

MIT
