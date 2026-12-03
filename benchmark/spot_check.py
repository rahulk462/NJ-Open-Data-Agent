"""Write benchmark/SPOT_CHECK.md: a stratified sample of 20 questions with gold answers and how each
was computed, plus what the agents answered, for a human to verify against the sources."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark.score import value_correct  # noqa: E402

PER_CAT = {"lookup": 6, "spatial": 6, "comparison": 4, "needs_clarification": 2, "out_of_scope": 2}


def fmt(v):
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, list):
        return ", ".join(map(str, v))
    return "" if v is None else str(v)


def main(configs: list[str]):
    qs = [json.loads(l) for l in (HERE / "questions.jsonl").read_text().splitlines()]
    runs = {}
    for c in configs:
        p = HERE / "results" / f"{c.replace(':', '__')}.jsonl"
        if p.exists():
            runs[c] = {json.loads(l)["id"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
    rnd = random.Random(7)
    pick = []
    for cat, n in PER_CAT.items():
        pool = [q for q in qs if q["category"] == cat]
        pick += sorted(rnd.sample(pool, n), key=lambda q: q["id"])
    L = ["# Spot-check sample (20 questions)", "",
         "A seeded random sample, stratified by category. Please check each gold answer against the source and tick",
         "`hand_checked` in questions.jsonl for the ones that hold. Gold answers are computed by",
         "`benchmark/build_questions.py` straight from `data/processed/`.", ""]
    for q in pick:
        L.append(f"### {q['id']} ({q['category']}): {q['question']}")
        if q["behavior"] == "answer":
            L.append(f"- **Gold:** {fmt(q['gold'])}" + (f" (also accepted: {', '.join(fmt(a['gold']) for a in q['alt'])})" if q.get("alt") else ""))
            L.append(f"- **How:** {q['how']}; datasets: {', '.join(q['gold_datasets'])}")
        else:
            L.append(f"- **Gold behaviour:** {q['behavior']} ({q['how']})")
        for c, rows in runs.items():
            a = rows.get(q["id"])
            if not a:
                continue
            ok = value_correct(q, a) if q["behavior"] == "answer" else a["action"] == q["behavior"]
            txt = a["text"].replace("\n", " ")
            L.append(f"- {'✅' if ok else '❌'} `{c}`: {a['action']}: {txt[:220]}")
        L.append("")
    (HERE / "SPOT_CHECK.md").write_text("\n".join(L))
    print(f"wrote {HERE / 'SPOT_CHECK.md'}")


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["rules", "qwen2.5-3b:full"])
