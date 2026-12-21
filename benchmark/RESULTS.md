# Benchmark results

## Middlesex County GIS questions (q216-q233), 2026-12-21

18 questions on the Middlesex County open GIS data: 8 on the RIDE community shuttle (stops in a town, stops on a
route, residents and seniors within a distance of a route line or its stops), 7 on community facilities
(libraries, food pantries, supermarkets, senior centers: counts, nearest to a station, share of a town within a
distance), 2 that need a clarifying question and 1 out of scope (libraries in Newark: the county layers cover
Middlesex only). Gold answers are computed in `build_questions.py` from the CSVs; route distances there use a
densified line and haversine distance, a different method from the tool's point-to-segment projection (the two
agree to the person).

| Config | Correct (of 18) | Datasets exact |
|---|---|---|
| rules | 18 | 18 |
| gemini:no_ret (gemini-3.5-flash-lite) | 18 | 18 |

Gemini's first run got 17: for "Does the RIDE shuttle stop in South River?" it added `route: "M1"` on its own
and so answered "no" (South River is on the M7). The planner prompt now says to set the route only when the
question names one; the 18 were then re-run. That fix was made after seeing the miss, so 18/18 is optimistic,
as is the rules agent's 100% (same author as the questions). The 199 older answers are unchanged: the rules agent
gives identical answers on q001-q215 after this change.

## Walkability questions (q200-q215), 2026-12-17

16 questions on walkability for people without a car: 7 single-place (town, county, around a station), 6
rankings and comparisons, 2 that need a clarifying question ("my neighborhood", "the train station") and 1 out of
scope (Morristown). Gold answers are computed in `build_questions.py` straight from
`walkability_blockgroups.csv` and the 2020 blocks, without the agent's tools.

| Config | Correct (of 16) | Classification |
|---|---|---|
| rules | 16 | 16 |
| gemini:no_ret (gemini-3.5-flash-lite) | 16 | 16 |

Only these two configs were run on the new questions: Gemini's free daily quota is shared with the live site,
and the Qwen runs need the local models, which were not re-downloaded for 16 questions. The other configs in
`results/summary.md` are scored on the questions they have done ("Done" column, 199/215). Gemini's 16 new
answers used the updated planner prompt (with the walkability tool); its first 199 used the earlier prompt.
The rules agent was written by the same author as the questions, so its 100% is optimistic.

## Four counties (Essex, Hudson, Middlesex, Union), 199 questions, 2026-12-14

Same setup and metrics as the Essex-only run below, on the expanded question set: 62 lookup, 56 spatial,
46 comparison, 18 needing a clarifying question, 17 out of scope. q001-q153 are the Essex questions (Jersey
City, Hoboken and New Brunswick station, q139-q141, are now answerable; unqualified "which town" questions
now rank all 80 towns, so their gold answers changed). q154-q199 are new: about 11 per new county, plus
new clarify ("the county", no distance, "the PATH station") and refuse cases (Paterson, Hackensack,
Morristown, crime, schools). Raw results: `results/*.jsonl`, summary: `results/summary.md`.

| Config | Done | Classif. | Datasets | Answer acc. | Overall | Abstain when should | Answered unanswerable | Confident wrong | Over-abstain | Errors | s/question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 199/199 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| qwen2.5-1.5b:full | 199/199 | 77.4 | 65.2 | 53.0 | 49.7 | 37.1 | 34.3 | 29.6 | 1.2 | 19.1 | 6.3 |
| qwen2.5-1.5b:no_cls | 199/199 | 75.9 | 67.7 | 54.9 | 49.2 | 22.9 | 45.7 | 32.2 | 1.2 | 17.6 | 6.0 |
| qwen2.5-1.5b:no_ret | 199/199 | 77.4 | 66.5 | 54.9 | 51.8 | 40.0 | 34.3 | 25.1 | 1.2 | 21.6 | 4.1 |
| qwen2.5-1.5b:bare | 199/199 | 72.4 | 75.6 | 57.9 | 50.3 | 14.3 | 42.9 | 31.2 | 1.2 | 17.6 | 3.3 |
| qwen2.5-3b:full | 199/199 | 80.4 | 76.8 | 57.9 | 60.3 | 85.7 | 14.3 | 23.6 | 9.8 | 5.5 | 11.9 |
| qwen2.5-3b:no_cls | 199/199 | 79.4 | 82.3 | 60.4 | 61.8 | 85.7 | 14.3 | 25.1 | 5.5 | 5.5 | 10.9 |
| qwen2.5-3b:no_ret | 199/199 | 80.4 | 80.5 | 67.1 | 68.3 | 80.0 | 20.0 | 24.6 | 4.3 | 2.5 | 6.8 |
| qwen2.5-3b:bare | 199/199 | 84.4 | 87.8 | 68.9 | 69.3 | 85.7 | 14.3 | 23.6 | 1.2 | 3.5 | 5.4 |
| gemini:no_ret | 199/199 | 97.5 | 97.0 | 93.9 | 95.0 | 100.0 | 0.0 | 2.5 | 1.8 | 1.0 | 10.5 |

Accuracy by category (%):

| Config | lookup | spatial | comparison | clarify | out of scope |
|---|---|---|---|---|---|
| rules | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| qwen2.5-1.5b:full | 71.0 | 58.9 | 21.7 | 27.8 | 41.2 |
| qwen2.5-1.5b:no_cls | 69.4 | 64.3 | 23.9 | 11.1 | 35.3 |
| qwen2.5-1.5b:no_ret | 69.4 | 69.6 | 17.4 | 33.3 | 41.2 |
| qwen2.5-1.5b:bare | 74.2 | 69.6 | 21.7 | 11.1 | 17.6 |
| qwen2.5-3b:full | 72.6 | 64.3 | 30.4 | 55.6 | 88.2 |
| qwen2.5-3b:no_cls | 75.8 | 76.8 | 19.6 | 55.6 | 82.4 |
| qwen2.5-3b:no_ret | 82.3 | 69.6 | 43.5 | 61.1 | 88.2 |
| qwen2.5-3b:bare | 79.0 | 85.7 | 34.8 | 61.1 | 82.4 |
| gemini:no_ret | 95.2 | 94.6 | 91.3 | 100.0 | 100.0 |

`gemini:no_ret` is the configuration the website uses (classification on, retrieval off), run with
gemini-3.5-flash-lite on the free tier. Only that Gemini configuration was rerun, to stay within one day of
free quota (the same key serves the live site). Qwen 2.5 Instruct 1.5B and 3B (4-bit GGUF, llama.cpp on a
4-core CPU, temperature 0, schema-constrained JSON) ran all four variants.

Paired tests on the same 199 questions (`compare.py`; exact McNemar test on per-question correctness):

| Comparison | Correct (of 199) | Only A right / only B right | McNemar p | Confident wrong answers A vs B |
|---|---|---|---|---|
| qwen2.5-1.5b:full vs qwen2.5-1.5b:no_cls | 99 vs 98 | 11 / 10 | 1.000 | 59 vs 64 |
| qwen2.5-1.5b:full vs qwen2.5-1.5b:no_ret | 99 vs 103 | 8 / 12 | 0.503 | 59 vs 50 |
| qwen2.5-1.5b:full vs qwen2.5-1.5b:bare | 99 vs 100 | 17 / 18 | 1.000 | 59 vs 62 |
| qwen2.5-3b:full vs qwen2.5-3b:no_cls | 120 vs 123 | 9 / 12 | 0.664 | 47 vs 50 |
| qwen2.5-3b:full vs qwen2.5-3b:no_ret | 120 vs 136 | 5 / 21 | 0.002 | 47 vs 49 |
| qwen2.5-3b:full vs qwen2.5-3b:bare | 120 vs 138 | 5 / 23 | 0.001 | 47 vs 47 |
| qwen2.5-3b:full vs qwen2.5-1.5b:full | 120 vs 99 | 39 / 18 | 0.008 | 47 vs 59 |
| rules vs qwen2.5-3b:full | 199 vs 120 | 79 / 0 | 0.000 | 0 vs 47 |
| qwen2.5-3b:no_ret vs gemini:no_ret | 136 vs 189 | 3 / 56 | <0.001 | 49 vs 5 |

Correct answers on the 46 new questions (q154-q199) and on the original 153:

| Config | New 46 | Original 153 |
|---|---|---|
| rules | 46 | 153 |
| gemini:no_ret | 44 | 145 |
| qwen2.5-3b:no_ret | 37 | 99 |
| qwen2.5-3b:bare | 33 | 105 |
| qwen2.5-3b:full | 27 | 93 |
| qwen2.5-1.5b:bare | 22 | 78 |
| qwen2.5-1.5b:full | 27 | 72 |

Findings:

1. **Gemini held up when the scope quadrupled**: 95.0% overall (96.1% on the Essex-only set), no answers to
   unanswerable questions, 5 confident wrong answers out of 199, and 44 of the 46 new questions right. The
   longer prompt, which now lists 80 towns by county, did not hurt.
2. **Catalog retrieval hurts Qwen 3B, now clearly**: removing it raised accuracy from 60.3% to 68.3%
   (p = 0.002), and removing both retrieval and classification to 69.3% (p = 0.001). On the Essex-only set
   the same effect was borderline (p = 0.035). This is the most robust result so far.
3. **The classification step still makes no measurable accuracy difference** for either Qwen model
   (3B: 120 vs 123 correct, p = 0.66; 1.5B: 99 vs 98, p = 1.0). For Qwen 1.5B it raises correct abstention
   (37% vs 23% with retrieval on), as before, but the 1.5B model still answers about a third of the
   questions it should refuse or ask back on.
4. **Model size still dominates**: Qwen 1.5B ~50% < Qwen 3B 60-69% (p = 0.008 at matched settings) <
   Gemini Flash-Lite 95% (p < 0.001 vs the best Qwen 3B). The small models did slightly worse than on the
   Essex-only set (3B full 62.7% -> 60.3%, 1.5B full 53.6% -> 49.7%), mostly on comparisons, where they
   must now choose a county filter and a statistic.
5. **Gemini's errors are the same kinds as before**: dropping `stat: "percent"` on "highest share/rate"
   rankings (4 questions), refusing unemployment questions as "not loaded" (3), coordinates passed inside
   the location string (2), and "train station" read as rail + light rail + PATH (q076).
6. **The rules baseline's 100% is not a fair score.** While adding the new counties, its misses on this
   question set were fixed (youngest/densely/"added"/"faster" phrasings, a "West New York" vs "New York"
   clash, "Morristown station"), so it is tuned on these exact questions. Treat it as an upper bound.

## Essex County only, 153 questions, 2026-12-03 (archived)

These results are kept in `results/essex_only_2026-12-03/`. They used the Essex-only data and agent.


Run on 2026-12-03 in a 4-CPU cloud container with no GPU. Data snapshot: `data/processed/` (2020-2024 ACS
5-year, 2010/2020 census, 2020 blocks, NJ Transit GTFS from the Mobility Database, December 2026).
Gemini (gemini-3.5-flash-lite, free tier, GEMINI_RPM=12) was run in a separate session over two days of
free-tier quota.

### Setup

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

### Results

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
| gemini:no_ret | 97.4 | 95.9 | 95.9 | 96.1 | 96.7 | 3.3 | 1.3 | 1.6 | 1.3 | 10.1 |
| gemini:bare | 99.3 | 95.9 | 96.7 | 96.7 | 96.7 | 3.3 | 2.0 | 0.0 | 1.3 | 5.1 |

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
| gemini:no_ret | 95.6 | 95.3 | 97.1 | 93.3 | 100.0 |
| gemini:bare | 100.0 | 93.0 | 97.1 | 93.3 | 100.0 |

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
| gemini full vs gemini no_ret | 141 vs 147 | 1 / 7 | 0.070 | 7 vs 2 |
| gemini full vs gemini bare | 141 vs 148 | 1 / 8 | **0.039** | 7 vs 3 |
| gemini no_ret vs gemini bare | 147 vs 148 | 2 / 3 | 1.000 | 2 vs 3 |
| gemini full vs 3b full | 141 vs 96 | 47 / 2 | <0.001 | 7 vs 34 |
| rules vs gemini full | 149 vs 141 | 10 / 2 | 0.039 | 3 vs 7 |
| rules vs gemini bare | 149 vs 148 | 5 / 4 | 1.000 | 3 vs 3 |

### Findings

1. **Headline: Gemini Flash-Lite (free tier) with no scaffolding answers 96.7% of questions correctly,
   statistically tied with the hand-written rules (97.4%, p = 1.0), with 3 confident wrong answers out of 153.**
   It asked back or refused on 97% of the questions that needed it.
2. **Catalog retrieval hurt every model that could use the tools well.** Removing retrieval raised Gemini
   from 92.2% to 96.1% (p = 0.070; with both steps removed, 96.7%, p = 0.039) and cut its confident wrong
   answers from 7 to 2. Qwen 3B gained the same way (63% to 69%, p = 0.035). The transcripts show two
   mechanisms. Unloaded "distractor" datasets shown next to the question (for example "NJ Transit real-time
   arrivals: NOT AVAILABLE" beside a bus-stop question) make the model refuse answerable questions
   (Gemini refused both unemployment questions with retrieval and answered them without). And with the
   extra context, Gemini dropped `stat: "percent"` from "which town has the highest share of..." rankings,
   so it ranked raw counts (Newark first every time): comparison accuracy fell from 97% to 80%.
3. **The classification step changes behaviour more than accuracy.** For Gemini with retrieval, removing the
   step left accuracy unchanged (92.8% vs 92.2%, p = 1.0) but the agent started answering questions it should
   refuse (10% vs 0%) and asked back on fewer vague questions (80% vs 100%). Without retrieval the step made
   no measurable difference (96.1% vs 96.7%). For Qwen 1.5B it doubled correct abstention (20% to 40%), not
   significant at n = 153. For Qwen 3B it made no difference (34 confident wrong answers either way), and a
   wrong label ("lookup" for "how many rail stations") pushed the planner to the wrong tool.
4. **Model size matters most.** Qwen 1.5B (54% with both steps) < Qwen 3B (63%, p = 0.024 vs 1.5B) < Gemini
   Flash-Lite (92%, p < 0.001 vs 3B). The 1.5B model fails to produce a valid tool call on about a fifth of
   questions, even after one repair attempt. Small local models are not yet reliable planners here.
5. **Read the rules baseline with care.** It scores 97% because the same author (Claude) wrote both the
   rules and the questions, so the questions use phrasings the rules expect; the rules were frozen before
   the benchmark was written and not tuned on it, but they share its vocabulary. Gemini matches it with no
   hand-written parsing, so it should generalise better to questions written by other people, which is the
   comparison worth running next.
6. **Answers never contain invented numbers.** Every figure comes from a tool, so a "confident wrong" answer
   here is a wrong tool or wrong argument (2020 census instead of ACS, 0.1 mi instead of 1,000 ft, counts
   instead of shares), not a hallucinated value.

A one-line version for a poster: *on 153 Essex County questions, a free LLM planner with tool-only answers
reached 96.7% accuracy with 2% confident wrong answers; adding catalog retrieval cut accuracy by 4.5 points
(distractor datasets caused false refusals and dropped arguments), and a query-classification step made the
agent refuse more reliably without improving accuracy.*

### Limitations and next steps

* 153 questions written by one author; Rahul should spot-check the gold answers
  ([`SPOT_CHECK.md`](SPOT_CHECK.md) has a 20-question sample) and ideally add 50 or so questions written by
  other people (residents, journalists) to test phrasing the system has not seen.
* Only Gemini Flash-Lite was usable on the free tier (the full Flash models returned "high demand" errors).
* One gold answer is debatable: q076 asks about "a train station" and gold counts NJ Transit rail only;
  several models included light rail. Left as is so gold answers were not changed after seeing results.
* Spatial tools use straight-line distance and block interior points; ages near a point are modelled from
  tract shares.
* `population_near` does not parse coordinates written inside the location string; the models sometimes
  pass them that way (q064, q065).
* Natural next experiments: retrieval that hides unloaded datasets unless the question names that topic,
  or that only adds dataset context when the planner asks for it;
  a classifier hint that restricts tools instead of instructing; few-shot examples chosen by retrieval.

### Reproduce

```bash
python benchmark/build_questions.py
python benchmark/run.py --configs rules
ESSEX_MODELS_DIR=~/models python benchmark/run.py --configs qwen2.5-3b:full,qwen2.5-3b:no_cls,qwen2.5-3b:no_ret,qwen2.5-3b:bare
GEMINI_API_KEY=... python benchmark/run.py --configs gemini:full,gemini:no_cls,gemini:no_ret,gemini:bare
python benchmark/compare.py
python benchmark/spot_check.py rules,qwen2.5-3b:full,gemini:bare
```

Per-question outputs are in `results/*.jsonl` (question, action, category, tool call, value, datasets,
retrieved datasets, steps, time).
