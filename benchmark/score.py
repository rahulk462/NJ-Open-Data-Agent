"""Score benchmark results: classification, dataset selection, accuracy, abstention behaviour."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def value_correct(q: dict, a: dict) -> bool:
    """Correct if the value matches the gold or any listed alternative (e.g. 2020 census vs ACS population)."""
    if any(_match({**q, "gold": alt["gold"]}, a) for alt in q.get("alt", [])):
        return True
    return _match(q, a)


def datasets_correct(q: dict, a: dict) -> bool:
    got = set(a.get("datasets") or [])
    return a.get("action") == "answer" and (got == set(q["gold_datasets"]) or
                                             any(got == set(alt["datasets"]) for alt in q.get("alt", [])))


def _match(q: dict, a: dict) -> bool:
    if a.get("action") != "answer":
        return False
    v, g = a.get("value"), q["gold"]
    t = q["answer_type"]
    if t == "number":
        try:
            v = float(v)
        except (TypeError, ValueError):
            return False
        if math.isnan(v):
            return False
        tol = max(q.get("tol", 0.005) * abs(g), 1e-6)
        return abs(v - g) <= tol
    if t == "entity":
        if isinstance(v, list):
            v = v[0] if len(v) == 1 else None
        return isinstance(v, str) and v == g
    if t == "entities":
        if isinstance(v, str):
            v = [v]
        return isinstance(v, list) and set(v) == set(g)
    return False


def score(qs: list[dict], rows: list[dict]) -> dict:
    by = {r["id"]: r for r in rows}
    n = len(qs)
    ans_q = [q for q in qs if q["behavior"] == "answer"]
    abst_q = [q for q in qs if q["behavior"] != "answer"]
    res = {"n": n, "completed": sum(1 for q in qs if q["id"] in by)}
    get = lambda q: by.get(q["id"], {"action": "missing", "category": "", "datasets": [], "retrieved": []})
    res["classification_acc"] = sum(get(q).get("category") == q["category"] for q in qs) / n
    res["behavior_acc"] = sum((get(q).get("action") if get(q).get("action") in ("answer", "clarify", "refuse")
                               else "answer") == q["behavior"] for q in qs) / n
    res["dataset_exact"] = sum(datasets_correct(q, get(q)) for q in ans_q) / len(ans_q)
    rec = [q for q in ans_q if get(q).get("retrieved")]
    res["retrieval_recall@k"] = (sum(set(q["gold_datasets"]) <= set(get(q)["retrieved"]) for q in rec) / len(rec)) if rec else None
    correct = [q for q in ans_q if value_correct(q, get(q))]
    res["answer_acc"] = len(correct) / len(ans_q)
    res["overall_acc"] = (len(correct) + sum(get(q).get("action") == q["behavior"] for q in abst_q)) / n
    res["abstain_when_should"] = sum(get(q).get("action") in ("clarify", "refuse") for q in abst_q) / len(abst_q)
    res["clarify_when_should"] = sum(get(q).get("action") == "clarify" for q in abst_q if q["behavior"] == "clarify") / \
        max(1, sum(q["behavior"] == "clarify" for q in abst_q))
    res["refuse_when_should"] = sum(get(q).get("action") == "refuse" for q in abst_q if q["behavior"] == "refuse") / \
        max(1, sum(q["behavior"] == "refuse" for q in abst_q))
    res["answered_unanswerable"] = sum(get(q).get("action") == "answer" for q in abst_q) / len(abst_q)
    wrong_conf = [q for q in qs if get(q).get("action") == "answer" and not value_correct(q, get(q))]
    res["confident_wrong_rate"] = len(wrong_conf) / n
    res["over_abstain"] = sum(get(q).get("action") in ("clarify", "refuse") for q in ans_q) / len(ans_q)
    res["errors"] = sum(get(q).get("action") == "error" for q in qs) / n
    per_cat = {}
    for c in ["lookup", "spatial", "comparison", "needs_clarification", "out_of_scope"]:
        cq = [q for q in qs if q["category"] == c]
        ok = [q for q in cq if (value_correct(q, get(q)) if q["behavior"] == "answer" else get(q).get("action") == q["behavior"])]
        per_cat[c] = len(ok) / len(cq) if cq else None
    res["acc_by_category"] = per_cat
    secs = [get(q).get("seconds") for q in qs if isinstance(get(q).get("seconds"), (int, float))]
    res["sec_per_q"] = sum(secs) / len(secs) if secs else None
    calls = [get(q).get("llm_calls") for q in qs if isinstance(get(q).get("llm_calls"), (int, float))]
    res["llm_calls_per_q"] = sum(calls) / len(calls) if calls else None
    return res


ORDER = ["rules", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "gemini"]


def _key(name: str):
    base = name.split("__")[0]
    variant = name.split("__")[1] if "__" in name else ""
    i = next((k for k, o in enumerate(ORDER) if base.startswith(o)), 99)
    return (i, base, ["full", "no_cls", "no_ret", "bare", ""].index(variant) if variant in
            ["full", "no_cls", "no_ret", "bare", ""] else 9)


def score_all(qs: list[dict]) -> dict:
    out = {}
    for p in sorted(RESULTS.glob("*.jsonl"), key=lambda p: _key(p.stem)):
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        # A config not yet run on newer questions is scored on the ones it has done ("Done" shows how many).
        done = {r["id"] for r in rows}
        sub = [q for q in qs if q["id"] in done] or qs
        r = score(sub, rows)
        r["n"] = len(qs)
        out[p.stem.replace("__", ":")] = r
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=2))
    pct = lambda v: "" if v is None else f"{100 * v:.1f}"
    hdr = ("| Config | Done | Classif. | Datasets | Answer acc. | Overall | Abstain when should | Answered unanswerable | "
           "Confident wrong | Over-abstain | Errors | s/question |")
    lines = [hdr, "|" + "---|" * 12]
    for k, r in out.items():
        sec = "" if r["sec_per_q"] is None else f"{r['sec_per_q']:.1f}"
        lines.append(f"| {k} | {r['completed']}/{r['n']} | {pct(r['classification_acc'])} | {pct(r['dataset_exact'])} | "
                     f"{pct(r['answer_acc'])} | {pct(r['overall_acc'])} | {pct(r['abstain_when_should'])} | "
                     f"{pct(r['answered_unanswerable'])} | {pct(r['confident_wrong_rate'])} | {pct(r['over_abstain'])} | "
                     f"{pct(r['errors'])} | {sec} |")
    lines += ["", "Accuracy by category (%):", "", "| Config | lookup | spatial | comparison | clarify | out of scope |",
              "|---|---|---|---|---|---|"]
    for k, r in out.items():
        c = r["acc_by_category"]
        lines.append(f"| {k} | {pct(c['lookup'])} | {pct(c['spatial'])} | {pct(c['comparison'])} | "
                     f"{pct(c['needs_clarification'])} | {pct(c['out_of_scope'])} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out
