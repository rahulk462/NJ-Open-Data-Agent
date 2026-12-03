# Essex County Open Data Agent: build plan

Scope: Essex County, NJ only. Goal for this first PR: a working demo plus a benchmark result.

## Layout

```
essex_agent/
  config.py            Essex FIPS codes, the 22 municipalities and aliases, other NJ places (out of scope)
  geo.py               haversine, point-in-polygon (no shapely needed)
  data/fetch.py        downloads REAL public data into data/processed/ (+ manifest.json, fetch_log.txt)
  data/store.py        loads data/processed/*.csv for the tools
  catalog.json         catalog of NJ / Essex datasets (name, description, columns, geography, available?)
  catalog.py           retrieval over the catalog (local TF-IDF vectors by default; Voyage/Gemini embeddings optional)
  tools/               census (ACS lookup with MOE math), spatial (population around a point, block-level),
                       transit (GTFS stops, people near stops), dataframe (safe filter/aggregate), places (resolve names), maps
  agent/               classifier (rules or LLM), llm agent (Claude via anthropic SDK; Gemini via REST), rule agent (no LLM baseline),
                       answer with receipts (datasets, steps, uncertainty, map), ask-back and refusal
benchmark/
  questions.jsonl      Essex questions with gold category, gold datasets, gold behaviour (answer/clarify/refuse),
                       and a gold answer spec computed from the data snapshot (hand_checked flag for Rahul)
  run.py               runs configurations (model x classifier on/off x retrieval on/off), writes results/
```

## Data sources (fetch.py)

* Census API ACS 5-year (2024, fallback 2023): municipalities (county subdivisions), tracts, county; estimates + MOE
* Census API 2010 SF1 P001001 and 2020 PL P1_001N by municipality (growth questions)
* TIGERweb: municipality boundaries (GeoJSON) and 2020 blocks (POP100 + internal point) for spatial math
* Census Gazetteer 2020: land area, internal points
* NJ Transit GTFS bus (mdb-508) and rail (mdb-509) via files.mobilitydatabase.org

Status (2026-12-03): all sources fetched and committed in data/processed. The Census API now requires a
key, so fetch.py falls back to the ACS table-based summary files on www2.census.gov and TIGERweb POP100
counts, which need none. Rule from the planning thread: do not stand in mocked data for real results.
Unit tests may use tiny synthetic fixtures under tests/fixtures, clearly labelled.

## LLM backends

Rahul has no Anthropic key. Gemini (env GEMINI_API_KEY, free tier) is supported with call spacing and
429 retries; free local models (Qwen 2.5 1.5B/3B via llama.cpp) run with no key. Claude (claude-opus-5-5 default, claude-sonnet-5-5, claude-haiku-5-5) stays supported via
ANTHROPIC_API_KEY. The rule-based agent is the no-LLM baseline and runs with no key.
