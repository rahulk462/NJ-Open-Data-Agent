"""LLM backends: local GGUF models via llama.cpp (free, CPU), Gemini (REST), Claude (anthropic SDK).

Every backend exposes  complete_json(system, user, schema) -> dict.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

MODELS_DIR = Path(os.environ.get("ESSEX_MODELS_DIR", Path.home() / "models"))

LOCAL_MODELS = {
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m.gguf"),
}


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Daily free-tier quota used up: stop the run (it resumes tomorrow) instead of recording errors."""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise LLMError(f"model did not return JSON: {text[:200]}")


class LocalLlama:
    """llama.cpp on CPU. The static system prompt is a shared prefix, so llama.cpp
    reuses its KV cache between calls and only the question part is re-evaluated."""

    def __init__(self, name: str, n_ctx: int = 4096, n_threads: int | None = None):
        from llama_cpp import Llama
        repo, fname = LOCAL_MODELS[name]
        path = MODELS_DIR / fname
        if not path.exists():
            raise LLMError(f"{path} not found. Download: huggingface.co/{repo}/resolve/main/{fname}")
        self.name = name
        self.llm = Llama(model_path=str(path), n_ctx=n_ctx, n_threads=n_threads or os.cpu_count(),
                         verbose=False, seed=0)
        # Keep KV states of earlier prompts so the long static system prompts of the
        # classifier and the planner are both reused (prefix match), not re-evaluated.
        from llama_cpp import LlamaRAMCache
        self.llm.set_cache(LlamaRAMCache(capacity_bytes=1 << 30))
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 300) -> dict:
        self.calls += 1
        kw = {"response_format": {"type": "json_object", "schema": schema} if schema else {"type": "json_object"}}
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0, max_tokens=max_tokens, **kw)
        return _extract_json(out["choices"][0]["message"]["content"])


def _strip_schema(s):
    """Gemini's responseSchema accepts an OpenAPI subset: drop keys it rejects."""
    if isinstance(s, dict):
        return {k: _strip_schema(v) for k, v in s.items() if k not in ("additionalProperties", "$schema", "default")}
    if isinstance(s, list):
        return [_strip_schema(x) for x in s]
    return s


class Gemini:
    """Google Gemini via REST (free tier). Retries 429/5xx with exponential backoff and
    spaces calls to stay under the free-tier requests-per-minute limit."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str | None = None, rpm: int | None = None):
        import requests  # noqa: F401
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_MODEL") or self.pick_model()
        self.name = self.model
        self.min_interval = 60.0 / float(rpm or os.environ.get("GEMINI_RPM", 8))
        self._last = 0.0
        self.calls = 0

    def pick_model(self) -> str:
        """Newest stable 'gemini-X-flash' model this key can call (model names change often)."""
        import requests
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params={"key": self.key,
                         "pageSize": 1000}, timeout=60)
        r.raise_for_status()
        best = None
        for m in r.json().get("models", []):
            name = m["name"].split("/")[-1]
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            mm = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash", name)
            if mm and (best is None or float(mm.group(1)) > best[0]):
                best = (float(mm.group(1)), name)
        if best is None:
            raise LLMError("no gemini-*-flash model available to this key; set GEMINI_MODEL")
        return best[1]

    def complete_json(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 400) -> dict:
        import requests
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens * 4,
                                 "responseMimeType": "application/json"},
        }
        if schema and os.environ.get("GEMINI_USE_SCHEMA", "0") == "1":
            body["generationConfig"]["responseSchema"] = _strip_schema(schema)
        delay = 5.0
        for attempt in range(8):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
            try:
                r = requests.post(self.URL.format(model=self.model), params={"key": self.key}, json=body, timeout=120)
            except requests.RequestException as e:
                err = str(e)
            else:
                if r.status_code == 200:
                    js = r.json()
                    try:
                        text = "".join(p.get("text", "") for p in js["candidates"][0]["content"]["parts"])
                    except (KeyError, IndexError):
                        raise LLMError(f"empty Gemini response: {json.dumps(js)[:300]}")
                    return _extract_json(text)
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise LLMError(err)
                if r.status_code == 429 and re.search(r"PerDay|per day|daily", r.text, flags=re.I):
                    raise QuotaExhausted(err)
                m = re.search(r'"retryDelay":\s*"(\d+)s"', r.text)
                if m:
                    delay = max(delay, float(m.group(1)) + 1)
            time.sleep(delay + random.random())
            delay = min(delay * 2, 120)
        raise LLMError(f"Gemini kept failing: {err}")


class Claude:
    def __init__(self, model: str | None = None):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("ESSEX_AGENT_MODEL", "claude-opus-5-5")
        self.name = self.model
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 400) -> dict:
        self.calls += 1
        msg = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user + "\n\nReply with only the JSON object."}])
        return _extract_json("".join(b.text for b in msg.content if b.type == "text"))


def make_backend(spec: str):
    """spec: 'qwen2.5-3b' | 'gemini' | 'gemini:<model>' | 'claude' | 'claude:<model>'."""
    if spec in LOCAL_MODELS:
        return LocalLlama(spec)
    if spec.startswith("gemini"):
        return Gemini(spec.split(":", 1)[1] if ":" in spec else None)
    if spec.startswith("claude"):
        return Claude(spec.split(":", 1)[1] if ":" in spec else None)
    raise LLMError(f"unknown backend {spec!r}")
