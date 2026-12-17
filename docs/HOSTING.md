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
  12 calls per visitor per minute, plus a daily allowance per visitor (see below). Free-tier quotas are per model, so the relay tries gemini-3.5-flash-lite
  (benchmarked), then gemini-3.1-flash-lite, then gemini-3.5-flash. Free-tier Gemini is often slow or hangs under load,
  so the calls are hedged: if a model hasn't answered after 3 seconds the next one is asked too and the first answer wins (twice through the list),
  a model that fails hands over at once, and no call waits more than 25 seconds (HEDGE_MS and MODEL_TIMEOUT_MS in
  relay/wrangler.toml). When all are used up, the site answers with the in-browser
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

## Daily Gemini allowance per visitor

So one person can't use up the whole free Gemini quota, the relay gives each visitor a daily allowance:

| Setting (in `relay/wrangler.toml`) | Default | Meaning |
|---|---|---|
| `DAILY_REQUEST_LIMIT` | 40 | Gemini calls per visitor per day. A question uses 1 or 2, so about 20 questions. |
| `DAILY_TOKEN_LIMIT` | 30000 | Gemini tokens (input plus output, as Gemini counts them) per visitor per day. |
| `MAX_INPUT_CHARS` | 8000 | Longest message the relay forwards in one call (about 2,000 tokens). |
| `MAX_OUTPUT_TOKENS` | 1200 | Most output tokens Gemini may write in one call. |

* A visitor is one IP address (for IPv6, one /64 block, which is usually one home or phone). People sharing
  one network, such as a campus Wi-Fi, share one allowance. Raise the limits if that becomes a problem.
* Allowances reset at midnight US Eastern time. Calls that fail on Gemini's side are not counted.
* When a visitor runs out, the relay answers HTTP 429 and the site says so, then answers with the in-browser
  Qwen model if one is loaded, otherwise with the rules agent, and suggests the Qwen models. It stops calling
  the relay for that visitor until the page is reloaded. Near the end of the allowance the site shows a heads-up.
* Usage is kept in a Cloudflare Durable Object (`VisitorUsage`, SQLite-backed, included in the free plan).
  `wrangler deploy` creates it, so **there is nothing to set up**: merging to `main` redeploys the relay with the
  limits on. The relay's address (`GET` on the relay URL) reports the limits and `"enforced": true` once it's live.
* **To change a limit:** edit the number in `relay/wrangler.toml` and push to `main` (or run
  **Actions → Deploy website → Run workflow**).
* If the Durable Object can't be reached (for example its own free quota of 100,000 requests a day is used up),
  the relay lets calls through rather than blocking everyone. Gemini's own free quota still applies.

Test the relay logic with `node --test relay/test/worker.test.mjs`.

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
