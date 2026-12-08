// Run: node --test relay/test
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import worker, { VisitorUsage, visitorKey, today } from "../worker.js";

const SYSTEM = "allowed system prompt";
const ORIGIN = "https://site.example";

function fakeUsageNamespace() {
  const objects = new Map();
  return {
    idFromName: (n) => n,
    get(id) {
      if (!objects.has(id)) {
        const data = new Map();
        objects.set(id, new VisitorUsage({ storage: { get: async (k) => data.get(k), put: async (k, v) => data.set(k, structuredClone(v)) } }));
      }
      const o = objects.get(id);
      return { fetch: (url, init) => o.fetch(new Request(url, init)) };
    },
  };
}

function env(extra = {}) {
  return {
    GEMINI_API_KEY: "k",
    ALLOWED_ORIGINS: ORIGIN,
    ALLOWED_PROMPT_HASHES: createHash("sha256").update(SYSTEM).digest("hex"),
    GEMINI_MODELS: "m1",
    USAGE: fakeUsageNamespace(),
    ...extra,
  };
}

function ask(e, ip = "203.0.113.5", user = "hi") {
  return worker.fetch(new Request("https://relay/", {
    method: "POST",
    headers: { Origin: ORIGIN, "CF-Connecting-IP": ip, "Content-Type": "application/json" },
    body: JSON.stringify({ system: SYSTEM, user, max_tokens: 300 }),
  }), e);
}

function mockGemini({ status = 200, tokens = 100 } = {}) {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push(JSON.parse(init.body));
    if (status !== 200) return new Response("{}", { status });
    return new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: "{}" }] } }], usageMetadata: { totalTokenCount: tokens } }));
  };
  return calls;
}

test("visitor keys: IPv4 as is, IPv6 by /64", () => {
  assert.equal(visitorKey("203.0.113.5"), "203.0.113.5");
  assert.equal(visitorKey("2001:db8:0:12::abcd"), "2001:db8:0:12::/64");
  assert.equal(visitorKey("2001:db8::1"), "2001:db8:0:0::/64");
  assert.equal(visitorKey("2001:0db8:0001:0002:0003:0004:0005:0006"), "2001:db8:1:2::/64");
  assert.equal(visitorKey(null), "unknown");
});

test("day is the New Jersey date", () => {
  assert.equal(today(new Date("2026-12-09T03:00:00Z")), "2026-12-08");
  assert.equal(today(new Date("2026-12-09T06:00:00Z")), "2026-12-09");
});

test("request cap: blocked after DAILY_REQUEST_LIMIT calls, other visitors unaffected", async () => {
  mockGemini();
  const e = env({ DAILY_REQUEST_LIMIT: "3" });
  for (let i = 0; i < 3; i++) assert.equal((await ask(e)).status, 200);
  const r = await ask(e);
  assert.equal(r.status, 429);
  const js = await r.json();
  assert.equal(js.error, "visitor_limit");
  assert.match(js.message, /midnight Eastern/);
  assert.equal((await ask(e, "198.51.100.7")).status, 200);
});

test("token cap: blocked once the visitor's tokens reach DAILY_TOKEN_LIMIT", async () => {
  mockGemini({ tokens: 400 });
  const e = env({ DAILY_TOKEN_LIMIT: "1000" });
  let r;
  for (let i = 0; i < 3; i++) {
    r = await ask(e);
    assert.equal(r.status, 200);
  }
  assert.deepEqual((await r.json()).usage, { requests_left: 37, tokens_left: 0 });
  assert.equal((await ask(e)).status, 429);
});

test("failed Gemini calls are not counted", async () => {
  mockGemini({ status: 503 });
  const e = env({ DAILY_REQUEST_LIMIT: "1" });
  assert.equal((await ask(e)).status, 502);
  assert.equal((await ask(e)).status, 502);
  mockGemini();
  assert.equal((await ask(e)).status, 200);
});

test("input length and output token caps", async () => {
  const calls = mockGemini();
  const e = env({ MAX_INPUT_CHARS: "10", MAX_OUTPUT_TOKENS: "500" });
  assert.equal((await ask(e, undefined, "x".repeat(11))).status, 413);
  assert.equal((await ask(e)).status, 200);
  assert.equal(calls.at(-1).generationConfig.maxOutputTokens, 500);
});

test("without the USAGE binding the relay still works", async () => {
  mockGemini();
  const e = env({ USAGE: undefined, DAILY_REQUEST_LIMIT: "1" });
  assert.equal((await ask(e)).status, 200);
  assert.equal((await ask(e)).status, 200);
});
