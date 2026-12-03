"""Glue for the in-browser demo (site/): the agent runs in Pyodide and JavaScript makes the LLM calls.

JavaScript calls `start(question, mode)` and then `step(session, text, error)` until it gets
{"type": "done"}. Each {"type": "llm"} reply carries the prompt to send to Gemini (through the relay)
or to the in-browser Qwen model; the model's raw text goes back to `step`. The agent logic is the same
generator code (`Agent.ask_steps`) that `Agent.ask` drives on a server, so answers match.
"""
from __future__ import annotations

import json
import itertools

from essex_agent import catalog
from essex_agent.agent.core import Agent, AgentConfig, LLMRequest
from essex_agent.agent.llm import LLMError, _extract_json
from essex_agent.data import store
from essex_agent.web import _clean

# Best benchmark settings for the LLM modes: classification on, catalog retrieval off
# (retrieval lowered accuracy for both Gemini and Qwen 3B, see benchmark/RESULTS.md).
MODES = {
    "rules": AgentConfig(backend="rules", classify=False, retrieval=True, retriever="tfidf"),
    "gemini": AgentConfig(backend="gemini", classify=True, retrieval=False),
    "qwen2.5-3b": AgentConfig(backend="qwen2.5-3b", classify=True, retrieval=False),
    "qwen2.5-1.5b": AgentConfig(backend="qwen2.5-1.5b", classify=True, retrieval=False),
}


class _External:
    """Placeholder backend: the calls are made by JavaScript."""
    calls = 0


_agents: dict[str, Agent] = {}
_sessions: dict[int, tuple] = {}
_ids = itertools.count(1)


def _agent(mode: str) -> Agent:
    if mode not in _agents:
        cfg = MODES[mode]
        _agents[mode] = Agent(cfg, backend=None if cfg.backend == "rules" else _External())
    return _agents[mode]


def boundaries() -> str:
    return json.dumps(store.boundaries())


def start(question: str, mode: str) -> str:
    agent = _agent(mode)
    sid = next(_ids)
    _sessions[sid] = (agent, agent.ask_steps(question.strip()[:500]), mode)
    return _advance(sid, reply=None, error=None)


def step(sid: int, text: str | None = None, error: str | None = None) -> str:
    reply = None
    # Pyodide passes JavaScript null/undefined as special objects, not None: only a real string is an error.
    error = error if isinstance(error, str) else None
    text = text if isinstance(text, str) else ""
    if error is None:
        try:
            reply = _extract_json(text or "")
        except (LLMError, ValueError) as e:
            error = str(e)
    return _advance(sid, reply, error)


def _advance(sid: int, reply, error) -> str:
    agent, gen, mode = _sessions[sid]
    try:
        req = gen.throw(LLMError(error)) if error is not None else gen.send(reply)
    except StopIteration as s:
        del _sessions[sid]
        return json.dumps(_payload(s.value.to_dict(), mode), default=str)
    except Exception as e:  # e.g. the classifier's reply was not JSON
        del _sessions[sid]
        return json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"})
    assert isinstance(req, LLMRequest)
    return json.dumps({"type": "llm", "session": sid, "system": req.system, "user": req.user,
                       "schema": req.schema, "max_tokens": req.max_tokens})


def cancel(sid: int) -> None:
    """Drop a question whose LLM call failed (JavaScript then retries it in a fallback mode)."""
    _sessions.pop(sid, None)


def _payload(a: dict, mode: str) -> dict:
    names = {e["id"]: e["name"] for e in catalog.load_catalog()}
    a["dataset_names"] = [names.get(d, d) for d in a.get("datasets", [])]
    a["retrieved_names"] = [names.get(d, d) for d in a.get("retrieved", [])]
    a["backend"] = mode
    return {"type": "done", "answer": _clean(a)}


def prompt_texts() -> list[str]:
    """The system prompts the relay accepts (it stores their SHA-256 hashes)."""
    from essex_agent.agent.core import CLASSIFIER_SYSTEM, PLANNER_RULES
    return [CLASSIFIER_SYSTEM, PLANNER_RULES]
