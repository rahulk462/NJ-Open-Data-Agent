"""Paired comparisons between configurations (same 153 questions): exact McNemar test on
per-question correctness, and the change in confident wrong answers."""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark.score import value_correct  # noqa: E402


def correct_vector(qs, rows):
    by = {r["id"]: r for r in rows}
    out = []
    for q in qs:
        a = by.get(q["id"], {"action": "missing"})
        out.append(value_correct(q, a) if q["behavior"] == "answer" else a.get("action") == q["behavior"])
    return out


def confident_wrong(qs, rows):
    by = {r["id"]: r for r in rows}
    return [by.get(q["id"], {}).get("action") == "answer" and not value_correct(q, by[q["id"]]) for q in qs]


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name):
    p = HERE / "results" / f"{name.replace(':', '__')}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else None


def compare(a: str, b: str, qs) -> str | None:
    ra, rb = load(a), load(b)
    if not ra or not rb or len(ra) < len(qs) or len(rb) < len(qs):
        return None
    ca, cb = correct_vector(qs, ra), correct_vector(qs, rb)
    wa, wb = confident_wrong(qs, ra), confident_wrong(qs, rb)
    only_a = sum(x and not y for x, y in zip(ca, cb))
    only_b = sum(y and not x for x, y in zip(ca, cb))
    p = mcnemar_p(only_a, only_b)
    rel = (sum(wb) - sum(wa)) / sum(wb) * 100 if sum(wb) else 0.0
    return (f"| {a} vs {b} | {sum(ca)} vs {sum(cb)} | {only_a} / {only_b} | {p:.3f} | {sum(wa)} vs {sum(wb)} "
            f"({abs(rel):.0f}% {'fewer' if rel >= 0 else 'more'} with A) |")


def main():
    qs = [json.loads(l) for l in (HERE / "questions.jsonl").read_text().splitlines()]
    lines = ["| Comparison | Correct (of 153) | Only A right / only B right | McNemar p | Confident wrong answers A vs B |",
             "|---|---|---|---|---|"]
    models = ["qwen2.5-1.5b", "qwen2.5-3b"] + sorted({p.stem.split("__")[0] for p in (HERE / "results").glob("gemini*__*.jsonl")})
    for m in models:
        for a, b in [("full", "no_cls"), ("full", "no_ret"), ("full", "bare")]:
            r = compare(f"{m}:{a}", f"{m}:{b}", qs)
            if r:
                lines.append(r)
    pairs = [("qwen2.5-3b:full", "qwen2.5-1.5b:full"), ("rules", "qwen2.5-3b:full")]
    for m in models[2:]:
        pairs += [(f"{m}:full", "qwen2.5-3b:full"), ("rules", f"{m}:full")]
    for a, b in pairs:
        r = compare(a, b, qs)
        if r:
            lines.append(r)
    text = "\n".join(lines) + "\n"
    (HERE / "results" / "paired.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
