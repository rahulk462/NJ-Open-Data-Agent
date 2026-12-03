# Benchmark results (Essex County, 153 questions)

Run on 2026-12-03 in a 4-CPU cloud container with no GPU. Data snapshot: `data/processed/` (2020-2024 ACS
5-year, 2010/2020 census, 2020 blocks, NJ Transit GTFS from the Mobility Database, December 2026).
Gemini (gemini-3.5-flash-lite, free tier) was run in a separate session; `full` and `no_cls` are complete.
`no_ret` and `bare` were cut off by the free tier's daily quota and will be added when they finish.

## Setup

* **Questions** (`questions.jsonl`): 45 lookup, 43 spatial, 35 comparison, 15 that need a clarifying
  question, 15 out of scope (outside Essex, data not loaded, predictions, opinions). Gold answers are
  computed by `build_questions.py` directly from the CSVs, independently of the agent's tools. Four
  "population of X" questions accept either the ACS estimate or the 2020 census count.
  Numbers must match within 0.5% (0.2% for rates, 1-2% for spatial sums, exact for counts).
* **Configurations**
  * `rules`: the no-LLM keyword baseline.
  * `gemini`: gemini-3.5-flash-lite through the free API tier (the full Flash models returned "high demand"
    errors on the free tier that night), temperature 0, JSON output.
  * `qwen2.5-1.5b`, `qwen2.5-3b`: Qwen 2.5 Instruct, 4-bit GGUF, llama.cpp on CPU, temperature 0, output
    constrained to the plan's JSON schema. Four variants each:
    `full` = classification step + catalog retrieval, `no_cls` = no classification step,
    `no_ret` = no retrieval (the planner sees only the tool list), `bare` = neither.
* **Metrics** (`score.py`): classification accuracy; dataset selection (datasets used exactly equal the gold
  set, over the 123 answerable questions); answer accuracy (answerable questions); overall accuracy (right
  number, or right clarify/refuse); abstain-when-should (clarify or refuse on the 30 that need it);
  confident wrong answers (gave a number or name that is wrong, over all 153); over-abstain (refused or
  asked back on an answerable question); errors (no valid tool call even after one repair attempt).

## Results

| Config | Classif. | Datasets | Answer acc. | Overall | Abstain when should | Answered unanswerable | Confident wrong | Over-abstain | Errors | s/question |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 98.7 | 99.2 | 96.7 | 97.4 | 100.0 | 0.0 | 2.0 | 0.8 | 0.0 | 0.0 |
| qwen2.5-1.5b:full | 78.4 | 65.0 | 58.5 | 53.6 | 40.0 | 33.3 | 22.9 | 1.6 | 20.9 | 7.9 |
| qwen2.5-1.5b:no_cls | 73.2 | 68.3 | 58.5 | 51.0 | 20.0 | 40.0 | 25.5 | 1.6 | 22.2 | 6.7 |
| qwen2.5-1.5b:no_ret | 78.4 | 63.4 | 54.5 | 50.3 | 40.0 | 33.3 | 28.8 | 2.4 | 17.6 | 4.6 |
| qwen2.5-1.5b:bare | 71.2 | 69.1 | 54.5 | 47.7 | 20.0 | 33.3 | 28.1 | 1.6 | 22.9 | 4.6 |
| qwen2.5-3b:full | 78.4 | 72.4 | 61.0 | 62.7 | 83.3 | 16.7 | 22.2 | 11.4 | 3.3 | 14.1 |
| qwen2.5-3b:no_cls | 77.1 | 78.9 | 64.2 | 65.4 | 80.0 | 20.0 | 22.2 | 8.9 | 3.3 | 12.9 |
| qwen2.5-3b:no_ret | 78.4 | 73.2 | 67.5 | 68.6 | 80.0 | 20.0 | 19.0 | 9.8 | 3.3 | 8.7 |
| qwen2.5-3b:bare | 81.7 | 80.5 | 66.7 | 68.6 | 83.3 | 13.3 | 20.9 | 4.9 | 5.2 | 8.0 |
| gemini:full | 98.0 | 95.1 | 90.2 | 92.2 | 100.0 | 0.0 | 4.6 | 2.4 | 1.3 | 10.3 |
| gemini:no_cls | 98.0 | 96.7 | 93.5 | 92.8 | 90.0 | 10.0 | 5.9 | 0.0 | 1.3 | 5.1 |

All values are percentages except s/question. For `no_cls` and `bare`, "classification" is read off the
planner's chosen tool or action.

Accuracy by category (%):

| Config | lookup | spatial | comparison | clarify | out of scope |
|---|---|---|---|---|---|
| rules | 100.0 | 100.0 | 88.6 | 100.0 | 100.0 |
| qwen2.5-1.5b:full | 73.3 | 65.1 | 31.4 | 20.0 | 46.7 |
| qwen2.5-1.5b:no_cls | 75.6 | 67.4 | 25.7 | 13.3 | 26.7 |
| qwen2.5-1.5b:no_ret | 62.2 | 69.8 | 25.7 | 20.0 | 46.7 |
| qwen2.5-1.5b:bare | 68.9 | 67.4 | 20.0 | 13.3 | 26.7 |
| qwen2.5-3b:full | 75.6 | 65.1 | 37.1 | 53.3 | 86.7 |
| qwen2.5-3b:no_cls | 82.2 | 69.8 | 34.3 | 53.3 | 86.7 |
| qwen2.5-3b:no_ret | 75.6 | 72.1 | 51.4 | 60.0 | 86.7 |
| qwen2.5-3b:bare | 75.6 | 76.7 | 42.9 | 73.3 | 80.0 |
| gemini:full | 95.6 | 93.0 | 80.0 | 100.0 | 100.0 |
| gemini:no_cls | 100.0 | 93.0 | 85.7 | 80.0 | 100.0 |

Paired tests on the same 153 questions (`compare.py`; exact McNemar test on per-question correctness):

| Comparison | Correct (of 153) | Only A right / only B right | McNemar p | Confident wrong answers, A vs B |
|---|---|---|---|---|
| 1.5b full vs 1.5b no_cls | 82 vs 78 | 8 / 4 | 0.388 | 35 vs 39 |
| 1.5b full vs 1.5b no_ret | 82 vs 77 | 8 / 3 | 0.227 | 35 vs 44 |
| 1.5b full vs 1.5b bare | 82 vs 73 | 15 / 6 | 0.078 | 35 vs 43 |
| 3b full vs 3b no_cls | 96 vs 100 | 2 / 6 | 0.289 | 34 vs 34 |
| 3b full vs 3b no_ret | 96 vs 105 | 3 / 12 | **0.035** | 34 vs 29 |
| 3b full vs 3b bare | 96 vs 105 | 6 / 15 | 0.078 | 34 vs 32 |
| 3b full vs 1.5b full | 96 vs 82 | 24 / 10 | **0.024** | 34 vs 35 |
| rules vs 3b full | 149 vs 96 | 55 / 2 | <0.001 | 3 vs 34 |
| gemini full vs gemini no_cls | 141 vs 142 | 3 / 4 | 1.000 | 7 vs 9 |
| gemini full vs 3b full | 141 vs 96 | 47 / 2 | <0.001 | 7 vs 34 |
| rules vs gemini full | 149 vs 141 | 10 / 2 | 0.039 | 3 vs 7 |

## Findings

0. **Headline: with Gemini (free tier), the agent gets 92% of questions right and gives a confidently wrong
   answer on under 5%.** It refused or asked back on every question it should have (100%) and answered none
   of the unanswerable ones. Without the classification step, overall accuracy is the same (92.8% vs
   92.2%, p = 1.0), but the agent starts answering questions it should refuse (10% of them vs 0%), falls
   from 100% to 80% on vague questions that need a clarifying question, and gives 9 confident wrong
   answers instead of 7 (22% fewer with the classification step). In other words, the classification step
   trades a little lookup accuracy for safer behaviour.
1. **Model size matters most.** Going from 1.5B to 3B parameters raised overall accuracy from 54% to 63%
   (p = 0.024) and abstention when it should from 40% to 83%. The 1.5B model fails to produce a valid tool
   call on about a fifth of questions, even after one repair attempt.
2. **For the small model, the scaffolding helps.** With Qwen 1.5B, the classification step doubled correct
   abstention (20% to 40%), and classification plus retrieval cut confident wrong answers from 43 to 35
   (19% fewer) and raised overall accuracy from 48% to 54%. None of these differences reaches p < 0.05 on
   153 questions, so treat them as a trend.
3. **For the 3B model, retrieval hurt.** Removing catalog retrieval raised overall accuracy from 63% to 69%
   (p = 0.035) and cut confident wrong answers from 34 to 29. The cause is visible in the transcripts:
   retrieval puts unloaded "distractor" datasets next to the question (for example "NJ Transit real-time
   arrivals: NOT AVAILABLE" beside a bus-stop question), and the model then refuses answerable questions
   (over-abstain 11.4% with retrieval, 4.9% with neither step). A wrong classifier label also pushes the
   planner to the wrong tool ("lookup" for "how many rail stations"), which the planner obeys.
   So, for this model, "adding a query-classification step" did **not** cut wrong answers
   (34 vs 34), and adding retrieval increased them by 17%.
4. **The keyword baseline beats every LLM here, but read that with care.** It scores 97% because the same
   person (Claude) wrote both the rules and the questions, so the questions use phrasings the rules
   expect; the rules were frozen before the benchmark was written and not tuned on it, but they were
   still written with the same vocabulary in mind. The fair conclusion is narrower: for a closed set of
   tools over one county's data, a deterministic parser is a strong, cheap baseline, and small local LLMs
   (1.5B to 3B) are not yet reliable planners. Gemini comes within 5 points of the rules
   (92% vs 97%, p = 0.039) without any hand-written parsing, so it would likely generalise better to
   questions written by other people, which is the comparison worth running next.
5. **Answers never contain invented numbers.** Every figure comes from a tool, so a "confident wrong" answer
   here is a wrong tool or wrong argument (2020 census instead of ACS, 0.1 mi instead of 1,000 ft, counting
   bus stops instead of stations), not a hallucinated value. That design choice is what keeps the
   wrong-answer rate down to the planner's mistakes.

## Limitations and next steps

* 153 questions written by one author; Rahul should spot-check the gold answers
  ([`SPOT_CHECK.md`](SPOT_CHECK.md) has a 20-question sample) and ideally add 50 or so questions written by
  other people (residents, journalists) to test phrasing the system has not seen.
* Gemini `no_ret` and `bare` are still to come (free-tier daily quota), and only Flash-Lite was usable on
  the free tier that night.
* Spatial tools use straight-line distance and block interior points; ages near a point are modelled from
  tract shares.
* `population_near` does not parse coordinates written inside the location string; the models sometimes
  pass them that way (q064, q065).
* Natural next experiments: retrieval that hides unloaded datasets unless the question names that topic;
  a classifier hint that restricts tools instead of instructing; few-shot examples chosen by retrieval.

## Reproduce

```bash
python benchmark/build_questions.py
python benchmark/run.py --configs rules
ESSEX_MODELS_DIR=~/models python benchmark/run.py --configs qwen2.5-3b:full,qwen2.5-3b:no_cls,qwen2.5-3b:no_ret,qwen2.5-3b:bare
GEMINI_API_KEY=... python benchmark/run.py --configs gemini:full,gemini:no_cls,gemini:no_ret,gemini:bare
python benchmark/compare.py
python benchmark/spot_check.py rules,qwen2.5-3b:full,qwen2.5-3b:bare
```

Per-question outputs are in `results/*.jsonl` (question, action, category, tool call, value, datasets,
retrieved datasets, steps, time).
