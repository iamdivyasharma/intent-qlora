# intent-qlora

**When is fine-tuning a small model worth it?** This repo answers that on a real
task: routing online-banking customer messages to one of 77 intents
([Banking77](https://arxiv.org/abs/2003.04807), 10,003 train / 3,080 test).

Three approaches, scored on the same test messages:

| | Approach | Training | Prompt |
| --- | --- | --- | --- |
| 1 | **Classic baseline**: TF-IDF (word + char n-grams) + logistic regression | 30 s on CPU | — |
| 2 | **LoRA / QLoRA fine-tune** of Qwen2.5-1.5B and 0.5B (16-bit or 4-bit NF4 base, r = 16 on all linear layers, loss on the answer only) | Kaggle T4 | ~44 tokens |
| 3 | **Prompted LLM**, no training: all 77 intents in the prompt + 10 retrieved similar examples, answer constrained to the label set (code ready; run pending) | none | ~1,000 tokens |

## Results

All runs scored on the same 3,080 Banking77 test messages. Fine-tuning on one Kaggle T4,
batch 16, LoRA r = 16 on all seven linear layers, loss on the answer only, 1 epoch
(5 for the 770-message run).

| Approach | Training data | Accuracy | Macro-F1 | Invalid labels | Speed | Training | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 10,003 | 91.3% | 0.914 | 0% | 0.07 ms/msg (CPU) | 39 s CPU | - |
| **Qwen2.5-1.5B, LoRA (16-bit)** | 9,772 | **92.6%** | **0.927** | 0.2% | 106 ms/msg | 41 min | 12.1 GB |
| Qwen2.5-1.5B, QLoRA (4-bit) | 9,772 | 92.2% | 0.923 | 0.2% | 111 ms/msg | 43 min | 13.7 GB |
| Qwen2.5-0.5B, QLoRA (4-bit) | 9,772 | 92.0% | 0.921 | 0% | **45 ms/msg** | **15 min** | 8.1 GB |
| TF-IDF + logistic regression | 770 (10 per intent) | 74.5% | 0.744 | 0% | 0.07 ms/msg | seconds | - |
| **Qwen2.5-1.5B, QLoRA (4-bit)** | **770 (10 per intent)** | **80.9%** | **0.821** | 3.4% | 113 ms/msg | 7.6 min | 13.7 GB |

LLM speed is per message at batch 32 on the T4, including generation of the label.
For reference, the dataset paper reports fine-tuned BERT at about 93%.

### What the numbers say

1. **With plenty of labels, the classic model is the right choice.** Fine-tuned LLMs gain only
   0.7-1.3 points over TF-IDF with all 10k examples, at ~650-1,500x the inference cost and a GPU.
2. **With few labels, the LLM earns its cost.** At 10 examples per intent the fine-tuned 1.5B
   model reaches 80.9% against 74.5% (+6.4 points). The classic model needs ~25 examples per
   intent (84.1%) to catch up. Labelling is the expensive part of a new intent taxonomy.
3. **The 0.5B model is nearly as good as the 1.5B** (92.0% vs 92.2%, both QLoRA) at 2.5x the speed
   and a third of the training time: for a closed label set, a smaller model is enough.
4. **QLoRA did not save memory here.** It used more than 16-bit LoRA (13.7 vs 12.1 GB), and was
   slower and slightly less accurate. At 1.5B parameters the weights are small; 4-bit only pays
   off when they dominate memory (7B and up). Measured and explained in
   [llm-sizing](https://github.com/iamdivyasharma/llm-sizing).
5. **Invalid labels appear with little data.** With 770 examples the model invented or misspelled
   a label 3.4% of the time (46 close matches recovered). Constrained decoding to the label set
   would remove these.

**Where every model struggles:** the same few intents, which differ by one idea rather than by
words: `transfer_not_received_by_recipient`, `pending_transfer`, `card_payment_not_recognised`,
`balance_not_updated_after_bank_transfer` (per-class F1 0.72-0.80). These are the cases to route
to a human or a larger model.

### Data efficiency (TF-IDF baseline, mean of 3 samples)

| Examples per intent | Training messages | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 5 | 385 | 0.646 | 0.644 |
| 10 | 770 | 0.745 | 0.744 |
| 25 | 1,925 | 0.841 | 0.841 |
| 50 | 3,826 | 0.884 | 0.884 |
| all | 10,003 | 0.913 | 0.914 |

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
