// Gemini relay for the Essex County agent's website (Cloudflare Worker, free plan).
//
// The website is public static files, so the Gemini key can't live there. This Worker keeps it as a
// secret and forwards only the agent's own two prompts (checked by SHA-256 hash), from the site's own
// origin, with short outputs, a per-minute rate limit and a daily
// allowance per visitor. It is not a general Gemini proxy.
//
// Settings (set by .github/workflows/deploy.yml):
//   secret GEMINI_API_KEY
//   var    ALLOWED_ORIGINS        comma list, e.g. https://you.github.io,http://localhost:8000
//   var    ALLOWED_PROMPT_HASHES  comma list of SHA-256 hex digests of the allowed system prompts
//   var    GEMINI_MODELS          comma list tried in order; first is gemini-3.5-flash-lite (the benchmarked model)
//   binding LIMITER               Workers rate-limit binding (wrangler.toml); skipped if absent
//   binding USAGE                 Durable Object (wrangler.toml) holding each visitor's daily usage; skipped if absent
//
// Per-visitor daily allowance (wrangler.toml [vars], all optional). A visitor is one IP address
// (one /64 block for IPv6). Counters reset at midnight US Eastern time.
//   DAILY_REQUEST_LIMIT  Gemini calls per visitor per day (default 40; one question uses 1 or 2 calls)
//   DAILY_TOKEN_LIMIT    Gemini tokens (input + output, as Gemini reports them) per visitor per day (default 30000)
//   MAX_INPUT_CHARS      longest user message accepted in one call (default 8000, about 2,000 tokens)
//   MAX_OUTPUT_TOKENS    output cap for one call (default 1200)
// Speed (optional):
//   HEDGE_MS             if a model hasn't answered after this long, also ask the next one (default 3000)
//   MODEL_TIMEOUT_MS     give up on one model's call after this long (default 25000)

const DEFAULTS = {
  DAILY_REQUEST_LIMIT: 40, DAILY_TOKEN_LIMIT: 30000, MAX_INPUT_CHARS: 8000, MAX_OUTPUT_TOKENS: 1200,
  HEDGE_MS: 3000, MODEL_TIMEOUT_MS: 25000,
};

function setting(env, name) {
  const v = Number(env[name]);
  return Number.isFinite(v) && v > 0 ? Math.floor(v) : DEFAULTS[name];
}

// Today's date in New Jersey, so allowances reset at local midnight.
export function today(now = new Date()) {
  return now.toLocaleDateString("en-CA", { timeZone: "America/New_York" });
}

// One visitor = one IPv4 address, or one IPv6 /64 (a single home or phone usually gets a whole /64).
export function visitorKey(ip) {
  if (!ip || !ip.includes(":")) return ip || "unknown";
  let [head, tail = ""] = ip.toLowerCase().split("::");
  const h = head ? head.split(":") : [], t = tail ? tail.split(":") : [];
  const groups = ip.includes("::") ? [...h, ...Array(Math.max(0, 8 - h.length - t.length)).fill("0"), ...t] : h;
  return groups.slice(0, 4).map((g) => g.replace(/^0+(?=.)/, "")).join(":") + "::/64";
}

// Durable Object, one instance per visitor. Each instance runs one request at a time, so the
// check-and-count below can't be raced by parallel calls from the same visitor.
export class VisitorUsage {
  constructor(state) {
    this.storage = state.storage;
  }

  async fetch(request) {
    const { op, day, tokens = 0, maxRequests, maxTokens } = await request.json();
    let u = (await this.storage.get("u")) || {};
    if (u.day !== day) u = { day, requests: 0, tokens: 0 };
    if (op === "reserve") {
      if (u.requests >= maxRequests || u.tokens >= maxTokens) return Response.json({ ok: false, ...u });
      u.requests += 1;
    } else if (op === "refund") {
      u.requests = Math.max(0, u.requests - 1);
    } else if (op === "add") {
      u.tokens += Math.max(0, Math.round(tokens));
    }
    await this.storage.put("u", u);
    return Response.json({ ok: true, ...u });
  }
}

async function usage(env, key, body) {
  const stub = env.USAGE.get(env.USAGE.idFromName(key));
  const r = await stub.fetch("https://usage/", { method: "POST", body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`usage store answered HTTP ${r.status}`);
  return r.json();
}

function cors(origin, ok) {
  return {
    "Access-Control-Allow-Origin": ok ? origin : "null",
    "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function reply(body, status, headers) {
  return new Response(JSON.stringify(body), { status, headers: { ...headers, "Content-Type": "application/json" } });
}

async function sha256(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const allowed = (env.ALLOWED_ORIGINS || "").split(",").map((s) => s.trim()).filter(Boolean);
    const originOk = allowed.includes(origin);
    const h = cors(origin, originOk);
    const models = (env.GEMINI_MODELS || env.GEMINI_MODEL || "gemini-3.5-flash-lite").split(",").map((s) => s.trim()).filter(Boolean);

    if (request.method === "OPTIONS") return new Response(null, { status: originOk ? 204 : 403, headers: h });
    const limits = {
      requests_per_day: setting(env, "DAILY_REQUEST_LIMIT"),
      tokens_per_day: setting(env, "DAILY_TOKEN_LIMIT"),
      max_input_chars: setting(env, "MAX_INPUT_CHARS"),
      max_output_tokens: setting(env, "MAX_OUTPUT_TOKENS"),
      enforced: Boolean(env.USAGE),
    };

    if (request.method === "GET") return reply({ ok: true, models, configured: Boolean(env.GEMINI_API_KEY), limits }, 200, h);
    if (request.method !== "POST") return reply({ error: "method not allowed" }, 405, h);
    if (!originOk) return reply({ error: "origin not allowed" }, 403, h);
    if (!env.GEMINI_API_KEY) return reply({ error: "relay has no GEMINI_API_KEY" }, 503, h);

    if (env.LIMITER) {
      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const { success } = await env.LIMITER.limit({ key: ip });
      if (!success) return reply({ error: "rate_limited", message: "Too many questions at once. Wait a minute." }, 429, h);
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return reply({ error: "bad json" }, 400, h);
    }
    const { system, user } = body || {};
    if (typeof system !== "string" || typeof user !== "string") return reply({ error: "bad request" }, 400, h);
    if (user.length > limits.max_input_chars) {
      return reply({ error: "too_long", message: `The question is too long for Gemini here (over ${limits.max_input_chars} characters).` }, 413, h);
    }
    const hashes = (env.ALLOWED_PROMPT_HASHES || "").split(",").map((s) => s.trim()).filter(Boolean);
    if (!hashes.includes(await sha256(system))) return reply({ error: "prompt not allowed" }, 403, h);
    const maxOutput = Math.min((Number(body.max_tokens) || 300) * 4, limits.max_output_tokens);

    // Per-visitor daily allowance: count this call before it goes to Gemini (refunded if Gemini fails),
    // then add the tokens Gemini reports. A visitor can go over the token cap by at most one call.
    let key = null;
    if (env.USAGE) {
      key = visitorKey(request.headers.get("CF-Connecting-IP"));
      let u = { ok: true };
      try {
        u = await usage(env, key, { op: "reserve", day: today(), maxRequests: limits.requests_per_day, maxTokens: limits.tokens_per_day });
      } catch {
        key = null; // usage store unavailable (e.g. its own free quota is used up): don't block visitors over it
      }
      if (!u.ok) {
        const questions = Math.floor(limits.requests_per_day / 2);
        return reply({
          error: "visitor_limit",
          message: `You've used today's Gemini allowance on this site (about ${questions} questions, or ${limits.tokens_per_day.toLocaleString("en-US")} tokens, per visitor per day). It resets at midnight Eastern time.`,
          used: { requests: u.requests, tokens: u.tokens },
          limits: { requests: limits.requests_per_day, tokens: limits.tokens_per_day },
        }, 429, h);
      }
    }
    const done = async (payload) => {
      if (!key) return reply(payload, 200, h);
      try {
        const u = await usage(env, key, { op: "add", day: today(), tokens: payload.tokens });
        payload.usage = {
          requests_left: Math.max(0, limits.requests_per_day - u.requests),
          tokens_left: Math.max(0, limits.tokens_per_day - u.tokens),
        };
      } catch {}
      return reply(payload, 200, h);
    };
    const fail = async (payload, status) => {
      if (key) await usage(env, key, { op: "refund", day: today() }).catch(() => {});
      return reply(payload, status, h);
    };

    // Ask the models in order, hedged: free-tier Gemini is often slow or hangs under load, so if the
    // current model hasn't answered after HEDGE_MS the next one is asked too, and the first answer wins
    // (the others are cancelled). The list is gone through twice. A model that fails (quota, 503) hands over to the next at once, and
    // no call may take longer than MODEL_TIMEOUT_MS. Quotas are per model, so this costs no shared quota.
    const geminiBody = JSON.stringify({
      systemInstruction: { parts: [{ text: system }] },
      contents: [{ role: "user", parts: [{ text: user }] }],
      generationConfig: { temperature: 0, maxOutputTokens: maxOutput, responseMimeType: "application/json" },
    });
    const ask = (m, signal) => askGemini(m, geminiBody, env.GEMINI_API_KEY, signal, setting(env, "MODEL_TIMEOUT_MS"), system.length + user.length);
    // Two rounds through the list: a call that hangs or gets a 503 usually succeeds when simply asked again.
    const r = await firstAnswer([...models, ...models], ask, setting(env, "HEDGE_MS"));
    if (r.ok) return done({ text: r.text, model: r.model, tokens: r.tokens });
    const { status = 502, ...payload } = r.error || { error: "upstream", message: "no Gemini model answered" };
    return fail(payload, status);
  },
};

// One Gemini call. Never throws: returns { ok: true, text, tokens, model } or { ok: false, error }.
async function askGemini(model, body, key, signal, timeoutMs, chars) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort("timeout"), timeoutMs);
  const stop = () => ac.abort("cancelled");
  signal.addEventListener("abort", stop);
  try {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: "POST", headers: { "Content-Type": "application/json", "x-goog-api-key": key }, body, signal: ac.signal,
    });
    const raw = await r.text();
    if (r.ok) {
      try {
        const js = JSON.parse(raw);
        const text = js.candidates[0].content.parts.map((p) => p.text || "").join("");
        const tokens = (js.usageMetadata && js.usageMetadata.totalTokenCount) || Math.ceil((chars + text.length) / 4);
        return { ok: true, text, tokens, model };
      } catch {
        return { ok: false, error: { status: 502, error: "empty response", message: raw.slice(0, 300) } };
      }
    }
    if (r.status === 429) {
      const daily = /PerDay|per day|daily/i.test(raw);
      return { ok: false, error: { status: 429, error: "quota", daily, message: daily ? "The free Gemini quota for today is used up." : "Gemini is busy right now." } };
    }
    return { ok: false, error: { status: 502, error: "upstream", upstream_status: r.status, message: `Gemini returned HTTP ${r.status}`, detail: raw.slice(0, 300) } };
  } catch {
    if (ac.signal.reason === "timeout") {
      return { ok: false, error: { status: 504, error: "timeout", message: `Gemini (${model}) took longer than ${Math.round(timeoutMs / 1000)} seconds.` } };
    }
    return { ok: false, error: { status: 502, error: "upstream", message: `Could not reach Gemini (${model}).` } };
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}

// Runs call(model, signal) for the models in order: the next one starts when the current one fails, or
// when hedgeMs pass without any answer. Resolves with the first success (cancelling the rest), or with
// the last failure once every model has failed.
export function firstAnswer(models, call, hedgeMs) {
  return new Promise((resolve) => {
    let next = 0, running = 0, finished = false, last = null, timer = null;
    const controllers = [];
    const launch = () => {
      clearTimeout(timer);
      if (finished) return;
      if (next >= models.length) {
        if (running === 0) { finished = true; resolve(last || { ok: false }); }
        return;
      }
      const ac = new AbortController();
      controllers.push(ac);
      running++;
      timer = setTimeout(launch, hedgeMs);
      call(models[next++], ac.signal).then((r) => {
        running--;
        if (finished) return;
        if (r.ok) {
          finished = true;
          clearTimeout(timer);
          controllers.forEach((c) => c.abort());
          resolve(r);
        } else {
          last = r;
          launch();
        }
      });
    };
    launch();
  });
}
