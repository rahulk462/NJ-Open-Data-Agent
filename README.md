# NJ Open Data Agent (Essex, Hudson, Middlesex and Union counties)

An agent that takes a plain-English question about **Essex, Hudson, Middlesex or Union County, New Jersey**
(80 municipalities, about 3 million people), works out which public
datasets can answer it, runs the analysis with real tools, and answers with receipts: the datasets used,
the steps taken, the uncertainty (ACS margins of error), and a map. When the question is vague it asks
back; when the data can't answer it, it says so.

Plus a **benchmark** of 199 questions with gold answers (153 from the original Essex-only version, 46 added
or re-labelled for the other three counties), used to compare a no-LLM baseline with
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

The processed data snapshot is committed in `data/processed/` (about 3.3 MB). The Python package keeps its
original name, `essex_agent`, so existing commands and the website keep working. To refresh it from the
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
its call. "Outside the covered area" and "ambiguous place" errors become a refusal or a clarifying question.

**Tools** (`essex_agent/tools.py`)

| Tool | What it does |
|---|---|
| `acs_lookup` | ACS 2020-2024 estimate for a town or the county, as a count or percent, with the Census Bureau's MOE formula for derived proportions; flags top-coded medians |
| `decennial_lookup` | 2010 and 2020 census counts and growth |
| `rank_municipalities` | ranks the 80 towns (or one county's towns), and tests whether the gap at the cut-off is statistically significant |
| `compare_places` | compares towns (or the county) and tests the difference at 90% confidence |
| `population_near` | people, seniors or children within a radius of a station, town center or lat/lon (2020 blocks; age groups apportioned from tract ACS shares) |
| `transit_stops` | counts bus stops, rail stations, light rail stations |
| `transit_coverage` | share of a town's residents within a radius of any stop of a mode |
| `dataframe_query` | safe filter + aggregate over tract/municipality/walkability tables (e.g. tracts with poverty > 30%) |
| `walkability` | how walkable a town, county or station area is (EPA National Walkability Index, 1-20, population-weighted), plus, for a town, the share of households with no car and of residents within a quarter mile of transit. Rankings and comparisons use `rank_municipalities` / `compare_places` with `source="walkability"` |

**Catalog** (`essex_agent/catalog.json`): 7 loaded datasets and 5 well-known NJ datasets that are *not*
loaded (school performance, crime, budgets/taxes, health, ridership). Retrieval surfaces the unloaded ones
too, which is how the planner learns that a crime question should be refused.

## Data sources

| File | Source | Vintage |
|---|---|---|
| `acs_municipalities.csv`, `acs_tracts.csv`, `acs_county.csv` | Census ACS table-based summary files (www2.census.gov), 17 tables, estimates + MOEs | 2020-2024 ACS 5-year |
| `decennial_municipalities.csv` | TIGERweb Census2010 / Census2020 county subdivisions (POP100, HU100) | 2010, 2020 census |
| `blocks_2020.csv` | TIGERweb 2020 blocks: POP100 and interior points (29,635 blocks, 3,027,089 people) | 2020 census |
| `municipalities.geojson`, `gazetteer_*.csv` | TIGERweb boundaries, 2020 Gazetteer (land area) | 2020 |
| `transit_stops.csv` | NJ Transit GTFS bus (mdb-508) and rail (mdb-509), PATH GTFS (mdb-3696), via Mobility Database: 6,271 bus stops, 50 rail, 41 light rail (Newark and Hudson-Bergen) and 16 PATH stop records in the four counties | Dec 2026 feed (PATH: 2026 feed) |

`fetch.py` tries the Census API first; the API now requires a (free) key, so without `CENSUS_API_KEY` it
falls back to the summary files and TIGERweb, which need no key. The NJ Transit-derived file is subject to
NJ Transit's developer terms.

## Benchmark

`benchmark/build_questions.py` writes `benchmark/questions.jsonl`: 199 questions (62 lookup, 56 spatial,
46 comparison, 18 needing clarification, 17 out of scope). Gold answers are computed by that script with
plain pandas, independently of the agent's tools. `benchmark/run.py` runs configurations and
`benchmark/score.py` reports classification accuracy, dataset selection, answer accuracy, abstention
behaviour and the rate of confident wrong answers. See [`benchmark/RESULTS.md`](benchmark/RESULTS.md).

## Walkability (for people without a car)

Walk Score is proprietary, so the agent uses the free **EPA National Walkability Index** (Smart Location
Database v3), fetched from EPA's public ArcGIS service by `python -m essex_agent.data.fetch --only walkability`.
It scores each block group 1-20 (least walkable, below average, above average, most walkable) from street
intersection density, distance to the nearest transit stop and the mix of jobs and homes. EPA's block groups use
2010 geography, so each 2020 census block is linked to the block group containing its interior point
(`walk_bg` in `blocks_2020.csv`) and town, county and station-area scores are 2020-population-weighted
averages. The index does not see sidewalks, crossings, traffic safety or hills, and has no margin of error;
answers say so.
