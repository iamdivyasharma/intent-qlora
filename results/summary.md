# Results

All runs scored on the same 3,080 Banking77 test messages.

| Approach | Accuracy | Macro-F1 | Invalid | ms / message | Prompt tokens | Training |
| --- | --- | --- | --- | --- | --- | --- |
| baseline:tfidf-logreg | 0.913 | 0.914 | 0.0% | 0.1 | - | 10,003 msgs, 39s CPU |
| lora16:qwen2.5-1.5b:full | 0.926 | 0.927 | 0.2% | 106.5 | 44 | 9,772 msgs, 41.22 min on Tesla T4 |
| qlora:qwen2.5-0.5b:full | 0.920 | 0.921 | 0.0% | 45.0 | 44 | 9,772 msgs, 14.9 min on Tesla T4 |
| qlora:qwen2.5-1.5b:full | 0.922 | 0.923 | 0.2% | 110.8 | 44 | 9,772 msgs, 42.78 min on Tesla T4 |
| qlora:qwen2.5-1.5b:k10 | 0.809 | 0.821 | 3.4% | 112.7 | 44 | 770 msgs, 7.56 min on Tesla T4 |

## Data efficiency (TF-IDF baseline, full test set)

| Examples per intent | Training messages | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 5 | 385 | 0.646 | 0.644 |
| 10 | 770 | 0.745 | 0.744 |
| 25 | 1,925 | 0.841 | 0.841 |
| 50 | 3,826 | 0.884 | 0.884 |
| all | 10,003 | 0.913 | 0.914 |
