"""Small web demo (standard library only).

  python -m essex_agent.web                      # no-LLM rule agent
  python -m essex_agent.web --backend qwen2.5-3b # local model (see README)
  GEMINI_API_KEY=... python -m essex_agent.web --backend gemini

Then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from essex_agent import catalog
from essex_agent.agent.core import Agent, AgentConfig
from essex_agent.data import store

STATIC = Path(__file__).with_name("static")
_lock = threading.Lock()


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def make_handler(agents: dict[str, Agent], default: str):
    names = {e["id"]: e["name"] for e in catalog.load_catalog()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/boundaries":
                return self._send(200, json.dumps(store.boundaries()).encode(), "application/json")
            if u.path == "/api/config":
                return self._send(200, json.dumps({"backends": list(agents), "default": default}).encode(),
                                  "application/json")
            if u.path == "/api/ask":
                qs = parse_qs(u.query)
                q = (qs.get("q") or [""])[0].strip()[:500]
                b = (qs.get("backend") or [default])[0]
                agent = agents.get(b, agents[default])
                if not q:
                    return self._send(400, b'{"error":"empty question"}', "application/json")
                with _lock:  # llama.cpp models are not thread-safe
                    a = agent.ask(q).to_dict()
                a["dataset_names"] = [names.get(d, d) for d in a.get("datasets", [])]
                a["retrieved_names"] = [names.get(d, d) for d in a.get("retrieved", [])]
                a["backend"] = agent.config.name
                return self._send(200, json.dumps(_clean(a), default=str).encode(), "application/json")
            return self._send(404, b"not found", "text/plain")

    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="rules", help="comma list: rules, qwen2.5-3b, gemini, claude")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    agents = {}
    for b in [x.strip() for x in args.backend.split(",") if x.strip()]:
        cfg = AgentConfig(backend=b, classify=b != "rules", retrieval=True)
        agents[b] = Agent(cfg)
    if "rules" not in agents:
        agents["rules"] = Agent(AgentConfig(backend="rules", classify=False, retrieval=True))
    default = [x.strip() for x in args.backend.split(",")][0]
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(agents, default))
    print(f"Essex County data agent on http://{args.host}:{args.port}  (backends: {', '.join(agents)})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
