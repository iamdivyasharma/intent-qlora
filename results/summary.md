# Results

All runs scored on the same 3,080 Banking77 test messages.

| Approach | Accuracy | Macro-F1 | Invalid | ms / message | Prompt tokens | Training |
| --- | --- | --- | --- | --- | --- | --- |
| baseline:tfidf-logreg | 0.913 | 0.914 | 0.0% | 0.1 | - | 10,003 msgs, 28s CPU |

## Data efficiency (TF-IDF baseline, full test set)

| Examples per intent | Training messages | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 5 | 385 | 0.646 | 0.644 |
| 10 | 770 | 0.745 | 0.744 |
| 25 | 1,925 | 0.841 | 0.841 |
| 50 | 3,826 | 0.884 | 0.884 |
| all | 10,003 | 0.913 | 0.914 |
