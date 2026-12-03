| Config | Done | Classif. | Datasets | Answer acc. | Overall | Abstain when should | Answered unanswerable | Confident wrong | Over-abstain | Errors | s/question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 153/153 | 98.7 | 99.2 | 96.7 | 97.4 | 100.0 | 0.0 | 2.0 | 0.8 | 0.0 | 0.0 |
| gemini:full | 153/153 | 98.0 | 95.1 | 90.2 | 92.2 | 100.0 | 0.0 | 4.6 | 2.4 | 1.3 | 10.3 |
| gemini:no_cls | 153/153 | 98.0 | 96.7 | 93.5 | 92.8 | 90.0 | 10.0 | 5.9 | 0.0 | 1.3 | 5.1 |
| gemini:bare | 3/153 | 2.0 | 2.4 | 2.4 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5.1 |

Accuracy by category (%):

| Config | lookup | spatial | comparison | clarify | out of scope |
|---|---|---|---|---|---|
| rules | 100.0 | 100.0 | 88.6 | 100.0 | 100.0 |
| gemini:full | 95.6 | 93.0 | 80.0 | 100.0 | 100.0 |
| gemini:no_cls | 100.0 | 93.0 | 85.7 | 80.0 | 100.0 |
| gemini:bare | 6.7 | 0.0 | 0.0 | 0.0 | 0.0 |
