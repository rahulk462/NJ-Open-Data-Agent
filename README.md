# Essex County Open Data Agent

An agent that takes a plain-English question about **Essex County, New Jersey**, works out which public
datasets can answer it, runs the analysis with real tools, and answers with receipts: the datasets used,
the steps taken, the uncertainty (ACS margins of error), and a map. When the question is vague it asks
back; when the data can't answer it, it says so.

Plus a **benchmark** of 153 Essex questions with gold answers, used to compare a no-LLM baseline with
free local LLMs (Qwen 2.5 1.5B / 3B, on CPU) and Gemini, each with and without a query-classification step
and catalog retrieval. Results: [`benchmark/RESULTS.md`](benchmark/RESULTS.md).

![demo](docs/img/demo_spatial.png)

## Try it online

The demo runs in the browser, free: the agent's Python code runs in the page (Pyodide), Gemini answers through
a small relay that keeps the API key secret, and Qwen 2.5 can run on your own GPU (WebLLM) with no key at all.
Setup and architecture: [`docs/HOSTING.md`](docs/HOSTING.md).

## Quick start

```bash
pip install pandas numpy requests fastembed          # fastembed: local embeddings for catalog search
python -m essex_agent.web                            # demo with the no-LLM agent -> http://localhost:8000
python -m pytest -q tests
python benchmark/run.py --configs rules              # benchmark the no-LLM baseline (seconds)
```

The processed data snapshot is committed in `data/processed/` (under 1 MB). To refresh it from the
sources: `python -m essex_agent.data.fetch`.

### With an LLM

* **Local, free, no key** (CPU, ~4 GB RAM for the 3B model):
  ```bash
  pip install llama-cpp-python
  mkdir -p ~/models && curl -L -o ~/models/qwen2.5-3b-instruct-q4_k_m.gguf \
    https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
  python -m essex_agent.web --backend qwen2.5-3b,rules
  ```
* **Gemini** (free tier key from aistudio.google.com): `GEMINI_API_KEY=... python -m essex_agent.web --backend gemini,rules`.
  The newest `gemini-*-flash` model is picked automatically (override with `GEMINI_MODEL`); calls are spaced
  for free-tier limits (`GEMINI_RPM`, default 8) and 429s are retried.
* **Claude**: `ANTHROPIC_API_KEY=... python -m essex_agent.web --backend claude` (`ESSEX_AGENT_MODEL` picks the model).

## How it works

```
question
  -> 1. classify      lookup | spatial | comparison | needs_clarification | out_of_scope   (LLM call, optional)
  -> 2. retrieve      top-4 datasets from essex_agent/catalog.json by embedding similarity (optional)
  -> 3. plan          one JSON tool call, or "clarify" / "refuse" with a message           (LLM call)
  -> 4. run tool      deterministic Python over the data snapshot
  -> 5. answer        the tool's text + uncertainty + steps + datasets + map data
```

The LLM never writes the numbers: it only chooses the tool and arguments, so every figure in an answer
comes from the data. A tool error (wrong measure name, say) is shown to the model once so it can repair
its call. "Not in Essex County" and "ambiguous place" errors become a refusal or a clarifying question.

**Tools** (`essex_agent/tools.py`)

| Tool | What it does |
|---|---|
| `acs_lookup` | ACS 2020-2024 estimate for a town or the county, as a count or percent, with the Census Bureau's MOE formula for derived proportions; flags top-coded medians |
| `decennial_lookup` | 2010 and 2020 census counts and growth |
| `rank_municipalities` | ranks the 22 towns, and tests whether the gap at the cut-off is statistically significant |
| `compare_places` | compares towns (or the county) and tests the difference at 90% confidence |
| `population_near` | people, seniors or children within a radius of a station, town center or lat/lon (2020 blocks; age groups apportioned from tract ACS shares) |
| `transit_stops` | counts bus stops, rail stations, light rail stations |
| `transit_coverage` | share of a town's residents within a radius of any stop of a mode |
| `dataframe_query` | safe filter + aggregate over tract/municipality tables (e.g. tracts with poverty > 30%) |

**Catalog** (`essex_agent/catalog.json`): 6 loaded datasets and 5 well-known NJ datasets that are *not*
loaded (school performance, crime, budgets/taxes, health, ridership). Retrieval surfaces the unloaded ones
too, which is how the planner learns that a crime question should be refused.

## Data sources

| File | Source | Vintage |
|---|---|---|
| `acs_municipalities.csv`, `acs_tracts.csv`, `acs_county.csv` | Census ACS table-based summary files (www2.census.gov), 17 tables, estimates + MOEs | 2020-2024 ACS 5-year |
| `decennial_municipalities.csv` | TIGERweb Census2010 / Census2020 county subdivisions (POP100, HU100) | 2010, 2020 census |
| `blocks_2020.csv` | TIGERweb 2020 blocks: POP100 and interior points (7,998 blocks, 863,728 people) | 2020 census |
| `municipalities.geojson`, `gazetteer_*.csv` | TIGERweb boundaries, 2020 Gazetteer (land area) | 2020 |
| `transit_stops.csv` | NJ Transit GTFS bus (mdb-508) and rail (mdb-509) via Mobility Database: 2,232 bus stops, 21 rail and 18 light rail stops in Essex | Dec 2026 feed |

`fetch.py` tries the Census API first; the API now requires a (free) key, so without `CENSUS_API_KEY` it
falls back to the summary files and TIGERweb, which need no key. The NJ Transit-derived file is subject to
NJ Transit's developer terms.

## Benchmark

`benchmark/build_questions.py` writes `benchmark/questions.jsonl`: 153 questions (45 lookup, 43 spatial,
35 comparison, 15 needing clarification, 15 out of scope). Gold answers are computed by that script with
plain pandas, independently of the agent's tools. `benchmark/run.py` runs configurations and
`benchmark/score.py` reports classification accuracy, dataset selection, answer accuracy, abstention
behaviour and the rate of confident wrong answers. See [`benchmark/RESULTS.md`](benchmark/RESULTS.md).
