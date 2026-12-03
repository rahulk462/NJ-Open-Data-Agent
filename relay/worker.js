// Gemini relay for the Essex County agent's website (Cloudflare Worker, free plan).
//
// The website is public static files, so the Gemini key can't live there. This Worker keeps it as a
// secret and forwards only the agent's own two prompts (checked by SHA-256 hash), from the site's own
// origin, with short outputs and a per-visitor rate limit. It is not a general Gemini proxy.
//
// Settings (set by .github/workflows/deploy.yml):
//   secret GEMINI_API_KEY
//   var    ALLOWED_ORIGINS        comma list, e.g. https://you.github.io,http://localhost:8000
//   var    ALLOWED_PROMPT_HASHES  comma list of SHA-256 hex digests of the allowed system prompts
//   var    GEMINI_MODEL           default gemini-3.5-flash-lite (the model the benchmark used)
//   binding LIMITER               Workers rate-limit binding (wrangler.toml); skipped if absent

const MAX_USER_CHARS = 8000;
const MAX_TOKENS = 300;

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
    const model = env.GEMINI_MODEL || "gemini-3.5-flash-lite";

    if (request.method === "OPTIONS") return new Response(null, { status: originOk ? 204 : 403, headers: h });
    if (request.method === "GET") return reply({ ok: true, model, configured: Boolean(env.GEMINI_API_KEY) }, 200, h);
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
    if (typeof system !== "string" || typeof user !== "string" || user.length > MAX_USER_CHARS) {
      return reply({ error: "bad request" }, 400, h);
    }
    const hashes = (env.ALLOWED_PROMPT_HASHES || "").split(",").map((s) => s.trim()).filter(Boolean);
    if (!hashes.includes(await sha256(system))) return reply({ error: "prompt not allowed" }, 403, h);
    const maxTokens = Math.min(Number(body.max_tokens) || MAX_TOKENS, MAX_TOKENS);

    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": env.GEMINI_API_KEY },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: system }] },
        contents: [{ role: "user", parts: [{ text: user }] }],
        generationConfig: { temperature: 0, maxOutputTokens: maxTokens * 4, responseMimeType: "application/json" },
      }),
    });
    const raw = await r.text();
    if (r.status === 429) {
      const daily = /PerDay|per day|daily/i.test(raw);
      return reply({ error: "quota", daily, message: daily ? "The free Gemini quota for today is used up." : "Gemini is busy right now." }, 429, h);
    }
    if (!r.ok) return reply({ error: "upstream", status: r.status, message: `Gemini returned HTTP ${r.status}`, detail: raw.slice(0, 300) }, 502, h);
    let text = "";
    try {
      text = JSON.parse(raw).candidates[0].content.parts.map((p) => p.text || "").join("");
    } catch {
      return reply({ error: "empty response", message: raw.slice(0, 300) }, 502, h);
    }
    return reply({ text, model }, 200, h);
  },
};
