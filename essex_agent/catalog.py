"""Retrieval over the dataset catalog.

Default: dense embeddings from BAAI/bge-small-en-v1.5 run locally with fastembed
(free, CPU). Fallback when fastembed is not installed: a small TF-IDF model in
numpy. Either way, the query is matched against each dataset's name,
description, columns and caveats.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

CATALOG_PATH = Path(__file__).with_name("catalog.json")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=None)
def load_catalog() -> list[dict]:
    return json.loads(CATALOG_PATH.read_text())


def entry_text(e: dict) -> str:
    return " ".join([e["name"], e["description"], e.get("geography", ""), " ".join(e.get("columns", [])),
                     e.get("caveats", "")])


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class _Tfidf:
    def __init__(self, docs: list[str]):
        toks = [_tokens(d) for d in docs]
        df = Counter(t for ts in toks for t in set(ts))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)])
        self.mat = np.vstack([self._vec(ts) for ts in toks])

    def _vec(self, toks: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, c in Counter(toks).items():
            if t in self.vocab:
                v[self.vocab[t]] = c
        v = v * self.idf
        nrm = np.linalg.norm(v)
        return v / nrm if nrm else v

    def scores(self, q: str) -> np.ndarray:
        return self.mat @ self._vec(_tokens(q))


class _Dense:
    def __init__(self, docs: list[str]):
        from fastembed import TextEmbedding  # optional dependency
        self.model = TextEmbedding(EMBED_MODEL)
        self.mat = np.array(list(self.model.embed(docs)))
        self.mat /= np.linalg.norm(self.mat, axis=1, keepdims=True)

    def scores(self, q: str) -> np.ndarray:
        v = np.array(list(self.model.query_embed(q)))[0]
        return self.mat @ (v / np.linalg.norm(v))


@lru_cache(maxsize=None)
def _index(kind: str):
    docs = [entry_text(e) for e in load_catalog()]
    if kind == "dense":
        try:
            return _Dense(docs)
        except Exception:
            kind = "tfidf"
    return _Tfidf(docs)


def retrieve(query: str, k: int = 4, kind: str = "dense") -> list[tuple[dict, float]]:
    idx = _index(kind)
    s = idx.scores(query)
    order = np.argsort(-s)[:k]
    cat = load_catalog()
    return [(cat[i], float(s[i])) for i in order]


def describe(entries: list[dict]) -> str:
    lines = []
    for e in entries:
        status = "AVAILABLE" if e["available"] else "NOT AVAILABLE"
        lines.append(f"- {e['id']} [{status}]: {e['name']}. {e['description']} Caveats: {e.get('caveats', '')}"
                     + (f" Tools: {', '.join(e['tools'])}." if e.get("tools") else ""))
    return "\n".join(lines)
