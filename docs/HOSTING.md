# Hosting the demo online (free)

The public demo is a static website on GitHub Pages. Nothing runs on a server except one tiny relay:

```
visitor's browser                                         free services
├─ Pyodide: the agent's Python code + data snapshot  ─┐
├─ WebLLM: Qwen 2.5 3B / 1.5B on the visitor's GPU    │   GitHub Pages: index.html, app.js, agent.zip
└─ fetch() ───────────────────────────────────────────┴─> Cloudflare Worker relay (relay/worker.js)
                                                            holds GEMINI_API_KEY as a secret ─> Gemini API
```

* **Gemini** (default when the relay is set up): fastest and most accurate (96% on the benchmark in the
  same "classification on, retrieval off" setting the site uses). The key never reaches the browser. The relay only
  accepts the agent's own two prompts (checked by hash), only from the site's origin, with short outputs and
  12 calls per visitor per minute. Free-tier quotas are per model, so the relay tries gemini-3.5-flash-lite
  (benchmarked), then gemini-3.5-flash, then gemini-3.1-flash-lite. When all are used up, the site answers with the in-browser
  model if one is loaded, otherwise with the rules agent, and says so.
* **Qwen 2.5 in the browser** (WebLLM): free for everyone, no key. First use downloads the model (about
  2 GB for 3B, 1 GB for 1.5B) into the browser cache. Needs WebGPU: desktop Chrome or Edge, recent Safari.
  Accuracy is lower (63 to 69% for 3B on the benchmark).
* **No-LLM rules agent**: instant, works everywhere.

Why not a Hugging Face Space or similar: since mid-2026, Docker and Gradio Spaces on free CPU hardware need a
paid HF plan, and other free server tiers have too little memory for a 3B model.

## One-time setup (about 10 minutes)

1. **Turn on Pages.** Repository **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. **Cloudflare account** (free, no card): sign up at <https://dash.cloudflare.com/sign-up>, then open
   **Workers & Pages** once so Cloudflare creates your `workers.dev` subdomain.
3. **Cloudflare API token:** <https://dash.cloudflare.com/profile/api-tokens> → **Create Token** →
   template **Edit Cloudflare Workers** → Continue → Create. Copy the token. Your **Account ID** is on the
   Workers & Pages overview page (right side).
4. **GitHub secrets:** repository **Settings → Secrets and variables → Actions → New repository secret**, three times:
   * `GEMINI_API_KEY`: your key from <https://aistudio.google.com/apikey>
   * `CLOUDFLARE_API_TOKEN`: the token from step 3
   * `CLOUDFLARE_ACCOUNT_ID`: the account ID from step 3
5. **Deploy:** **Actions → Deploy website → Run workflow** (it also runs on every push to `main`).

The site is then at `https://<github-user>.github.io/NJ-Open-Data-Agent/`.

Without the Cloudflare secrets the workflow still publishes the site, with the in-browser and rules modes only.
If you deploy the relay some other way, put its URL in a repository *variable* named `RELAY_URL`.

## Run it locally

```bash
python site/build.py --out _site            # add --relay-url http://localhost:8787 to use a local relay
python -m http.server 8000 --directory _site
# optional local relay:  cd relay && npx wrangler dev --port 8787
#   with relay/.dev.vars holding GEMINI_API_KEY, ALLOWED_ORIGINS=http://localhost:8000 and
#   ALLOWED_PROMPT_HASHES=$(python site/build.py --prompt-hashes)
```

## How the browser drives the agent

`Agent.ask_steps` (essex_agent/agent/core.py) is a generator: it yields each LLM request (system prompt,
user message, JSON schema) and is sent back the model's reply. On a server `Agent.ask` answers those
requests with llama.cpp, Gemini or Claude; in the browser `essex_agent/browser.py` hands them to
JavaScript, which calls the relay or WebLLM. Same code path, so answers and receipts match the benchmark.
The site uses classification on and catalog retrieval off for the LLM modes, the best-measured setting.
