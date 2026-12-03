import json
import zipfile
from pathlib import Path

from essex_agent import browser

ROOT = Path(__file__).resolve().parent.parent


def test_browser_rules_round_trip():
    r = json.loads(browser.start("What is the poverty rate in Newark?", "rules"))
    assert r["type"] == "done" and r["answer"]["action"] == "answer"


def test_browser_llm_round_trip():
    r = json.loads(browser.start("What is the population of Newark?", "gemini"))
    assert r["type"] == "llm" and r["max_tokens"] == 20
    r = json.loads(browser.step(r["session"], '{"category": "lookup"}'))
    assert r["type"] == "llm" and "Classifier says: lookup" in r["user"]
    plan = {"action": "answer", "tool": "acs_lookup", "args": {"place": "Newark", "measure": "population"}, "message": ""}
    r = json.loads(browser.step(r["session"], "```json\n" + json.dumps(plan) + "\n```"))
    assert r["type"] == "done" and r["answer"]["value"] and r["answer"]["llm_calls"] == 2


def test_browser_bad_json_is_an_error_not_a_crash():
    r = json.loads(browser.start("What is the population of Newark?", "gemini"))
    r = json.loads(browser.step(r["session"], "not json"))
    assert r["type"] == "error"


def test_site_build(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "site"))
    import build
    build.main(["--out", str(tmp_path), "--relay-url", "https://relay.example"])
    assert json.loads((tmp_path / "config.json").read_text())["relay_url"] == "https://relay.example"
    names = zipfile.ZipFile(tmp_path / "agent.zip").namelist()
    assert "essex_agent/browser.py" in names and "essex_agent/catalog.json" in names
    assert "data/processed/blocks_2020.csv" in names and "essex_agent/data/fetch.py" not in names
    assert len(build.prompt_hashes().split(",")) == 2


def test_browser_step_ignores_non_string_error():
    """Pyodide passes JavaScript null as a JsNull object, not None; it must not count as an error."""
    r = json.loads(browser.start("What is the population of Newark?", "gemini"))
    r = json.loads(browser.step(r["session"], '{"category": "lookup"}', object()))
    assert r["type"] == "llm"
