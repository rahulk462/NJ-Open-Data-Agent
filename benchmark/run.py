"""Run agent configurations over benchmark/questions.jsonl and score them.

  python benchmark/run.py --configs rules
  python benchmark/run.py --configs qwen2.5-3b:full,qwen2.5-3b:no_cls,qwen2.5-3b:no_ret,qwen2.5-3b:bare
  python benchmark/run.py --configs gemini:full,gemini:no_cls,gemini:no_ret,gemini:bare
  python benchmark/run.py --score-only

Variants: full = classification step + catalog retrieval; no_cls = no classification
step; no_ret = no retrieval; bare = neither. Results are appended per question to
benchmark/results/<config>.jsonl, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from essex_agent.agent.core import Agent, AgentConfig  # noqa: E402
from benchmark.score import score_all  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
VARIANTS = {"full": (True, True), "no_cls": (False, True), "no_ret": (True, False), "bare": (False, False)}


def load_questions(path: Path = HERE / "questions.jsonl") -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def config_from(spec: str) -> AgentConfig:
    if spec == "rules":
        return AgentConfig(backend="rules", classify=False, retrieval=False)
    backend, _, variant = spec.rpartition(":")
    if variant not in VARIANTS:
        backend, variant = spec, "full"
    cls, ret = VARIANTS[variant]
    return AgentConfig(backend=backend, classify=cls, retrieval=ret)


def slug(spec: str) -> str:
    return spec.replace(":", "__").replace("/", "_")


def run_config(spec: str, questions: list[dict], limit: int | None = None, backends: dict | None = None) -> Path:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{slug(spec)}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [q for q in questions if q["id"] not in done][:limit]
    if not todo:
        print(f"[{spec}] nothing to do ({len(done)} done)")
        return out
    cfg = config_from(spec)
    backends = backends if backends is not None else {}
    llm = backends.get(cfg.backend)
    agent = Agent(cfg, backend=llm)
    if cfg.backend != "rules":
        backends[cfg.backend] = agent.llm
    print(f"[{spec}] running {len(todo)} questions", flush=True)
    cats: dict[str, str] = {}
    csec: dict[str, float] = {}
    if cfg.classify and cfg.backend != "rules":
        # Pass 1: classify everything, so the classifier prompt prefix stays cached.
        tc = time.time()
        for q in todo:
            try:
                t1 = time.time()
                cats[q["id"]] = agent.classify(q["question"])
                csec[q["id"]] = time.time() - t1
            except Exception as e:
                if type(e).__name__ == "QuotaExhausted":
                    raise
        print(f"[{spec}] classified {len(cats)} in {time.time() - tc:.0f}s", flush=True)
    t0 = time.time()
    with out.open("a") as fh:
        for i, q in enumerate(todo, 1):
            try:
                a = agent.ask(q["question"], category=cats.get(q["id"])).to_dict()
                if q["id"] in cats:  # count the classification call made in pass 1
                    a["llm_calls"] = a.get("llm_calls", 0) + 1
                    a["seconds"] = round(a.get("seconds", 0) + csec.get(q["id"], 0), 2)
            except Exception as e:
                if type(e).__name__ == "QuotaExhausted":
                    print(f"[{spec}] daily quota exhausted after {i - 1} questions; rerun later to resume", flush=True)
                    raise  # never let one question kill the run
                a = {"question": q["question"], "action": "error", "category": "", "text": str(e), "error":
                     traceback.format_exc()[-500:], "value": None, "datasets": [], "retrieved": []}
            a.pop("map", None)
            a.pop("table", None)
            a["id"] = q["id"]
            a["config"] = spec
            fh.write(json.dumps(a, default=str) + "\n")
            fh.flush()
            if i % 10 == 0:
                el = time.time() - t0
                print(f"[{spec}] {i}/{len(todo)}  {el / i:.1f}s/question", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="rules")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args(argv)
    qs = load_questions()
    if not args.score_only:
        backends: dict = {}
        for spec in [c.strip() for c in args.configs.split(",") if c.strip()]:
            try:
                run_config(spec, qs, args.limit, backends)
            except Exception as e:
                print(f"[{spec}] FAILED: {e}", flush=True)
    score_all(qs)


if __name__ == "__main__":
    main()
