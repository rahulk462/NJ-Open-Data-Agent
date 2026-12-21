// In-browser front end for the NJ Open Data Agent (Essex, Hudson, Middlesex and Union counties).
// The agent (Python) runs in Pyodide; this file makes its LLM calls: Gemini through the relay
// (relay/worker.js keeps the key secret), or Qwen 2.5 on the visitor's GPU through WebLLM.
// If Gemini is unavailable (quota used up, relay down) the question is answered by the in-browser
// model when it is loaded, otherwise by the no-LLM rules agent, and the answer says so.

const WEBLLM_URL = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";
const QWEN = {
  "qwen2.5-3b": { id: "Qwen2.5-3B-Instruct-q4f16_1-MLC", label: "Qwen 2.5 3B in your browser (about 2 GB download, needs WebGPU)" },
  "qwen2.5-1.5b": { id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC", label: "Qwen 2.5 1.5B in your browser (about 1 GB download, needs WebGPU)" },
};
const EXAMPLES = [
  "How many seniors live within half a mile of South Orange station?", "Which three Middlesex towns grew fastest between 2010 and 2020?",
  "What is the poverty rate in Newark?", "Compare median household income in Hoboken and Jersey City",
  "What share of Elizabeth residents live within a quarter mile of a bus stop?", "How many people live within half a mile of Journal Square PATH station?",
  "How many census tracts in Union County have a poverty rate above 30%?", "Is Edison a good place to live without a car?", "Which Union County town is most walkable?",
  "How many seniors live within 3/4 mile of the M7 RIDE shuttle route?", "What share of Perth Amboy residents live within half a mile of a supermarket?",
  "What is the crime rate in Irvington?", "What is the population of Orange?"];

const $ = (id) => document.getElementById(id);
const q = $("q"), modeSel = $("mode"), go = $("go"), out = $("out"), statusEl = $("status");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const setStatus = (html) => { statusEl.innerHTML = html; };

let B = null;            // the Python module essex_agent.browser
let cfg = {};            // config.json: { relay_url }
let engine = null, engineModel = null, engineLoading = null;
let busy = false;
let geminiLimit = null;  // set when the relay says this visitor's daily Gemini allowance is used up
let geminiLeft = null;   // { requests_left, tokens_left } from the relay's last answer
let hasGPU = false;    // WebGPU with a usable adapter
let hasF16 = true;     // GPU supports 16-bit shaders (else use the q4f32 model builds)

// ---------------------------------------------------------------- map
const map = L.map("map").setView([40.62, -74.30], 10);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, attribution: "&copy; OpenStreetMap" }).addTo(map);
let bounds = null;
const layer = L.layerGroup().addTo(map);
function draw(m) {
  layer.clearLayers();
  if (!m) return;
  if (bounds && m.munis && m.munis.length) {
    bounds.eachLayer((l) => {
      if (m.munis.includes(l.feature.properties.municipality)) L.geoJSON(l.feature, { style: { color: "#d0611e", weight: 2, fillOpacity: 0.15 } }).addTo(layer);
    });
  }
  if (m.lines) m.lines.forEach((l) => L.polyline(l.coords, { color: "#1f5fa8", weight: 4, opacity: 0.8 }).bindTooltip(l.label || "").addTo(layer));
  if (m.points) m.points.forEach((p) => L.circleMarker([p.lat, p.lon], { radius: p.mode === "bus" ? 2 : 5, color: p.mode === "bus" ? "#555" : "#d0611e", weight: 1 }).bindTooltip(p.stop_name).addTo(layer));
  if (m.center) {
    L.circle(m.center, { radius: m.radius_mi * 1609.344, color: "#d0611e", fillOpacity: 0.12 }).addTo(layer);
    L.marker(m.center).bindTooltip(m.label || "").addTo(layer);
    map.fitBounds(L.circle(m.center, { radius: m.radius_mi * 1609.344 }).addTo(layer).getBounds(), { maxZoom: 15 });
  } else if (layer.getLayers().length && ((m.munis && m.munis.length) || m.lines || m.points)) {
    map.fitBounds(L.featureGroup(layer.getLayers()).getBounds(), { maxZoom: 14 });
  }
}

// ---------------------------------------------------------------- LLM calls
class LLMUnavailable extends Error {}
class GeminiLimitReached extends LLMUnavailable {}

async function callGemini(req, attempt = 1) {
  let r;
  try {
    r = await fetch(cfg.relay_url, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ system: req.system, user: req.user, max_tokens: req.max_tokens }),
      signal: AbortSignal.timeout(60000),
    });
  } catch (e) {
    throw new LLMUnavailable(e && e.name === "TimeoutError" ? "Gemini took over a minute to answer" : "the Gemini relay could not be reached");
  }
  const js = await r.json().catch(() => ({}));
  if (r.status === 429 && js.error === "visitor_limit") {
    // This visitor's daily Gemini allowance is used up: stop asking the relay until the page is reloaded.
    geminiLimit = js.message || "You've used today's Gemini allowance on this site.";
    throw new GeminiLimitReached(geminiLimit);
  }
  // Free-tier Gemini is sometimes briefly busy (503) or rate-limited per minute: retry twice before falling back.
  // Not after a timeout (504): the relay already waited on every model, so fall back straight away.
  const transient = r.status === 502 || r.status === 503 || (r.status === 429 && js.error === "quota" && !js.daily);
  if (transient && attempt < 3) {
    await new Promise((res) => setTimeout(res, 1500 * attempt));
    return callGemini(req, attempt + 1);
  }
  if (!r.ok) throw new LLMUnavailable(js.message || js.error || `the Gemini relay answered HTTP ${r.status}`);
  if (js.usage) geminiLeft = js.usage;
  return js.text;
}

const modelId = (mode) => (hasF16 ? QWEN[mode].id : QWEN[mode].id.replace("q4f16_1", "q4f32_1"));

async function loadEngine(mode) {
  if (engine && engineModel === mode) return engine;
  if (engineLoading) await engineLoading.catch(() => {});
  if (engine && engineModel === mode) return engine;
  if (!hasGPU) throw new LLMUnavailable("this browser has no WebGPU (try desktop Chrome or Edge)");
  engineLoading = (async () => {
    const webllm = await import(WEBLLM_URL);
    if (engine) { await engine.unload(); engine = null; }
    setStatus(`Loading ${esc(modelId(mode))}… <progress id="prog" max="1" value="0"></progress>`);
    const e = await webllm.CreateMLCEngine(modelId(mode), {
      initProgressCallback: (p) => {
        const bar = document.getElementById("prog");
        if (bar) bar.value = p.progress || 0;
        const t = statusEl.firstChild;
        if (t && t.nodeType === 3) t.textContent = p.text + " ";
      },
    });
    engine = e; engineModel = mode;
    setStatus(`${esc(modelId(mode))} is loaded and runs on your GPU. Later visits load it from the browser cache.`);
    return e;
  })();
  try { return await engineLoading; } finally { engineLoading = null; }
}

async function callQwen(mode, req) {
  const e = await loadEngine(mode);
  const messages = [{ role: "system", content: req.system }, { role: "user", content: req.user }];
  const base = { messages, temperature: 0, max_tokens: req.max_tokens };
  try {
    const r = await e.chat.completions.create({ ...base, response_format: { type: "json_object", schema: JSON.stringify(req.schema) } });
    return r.choices[0].message.content;
  } catch (err) {
    // If the JSON-schema grammar can't be built, fall back to plain JSON mode.
    if (!/grammar|schema/i.test(String(err))) throw err;
    const r = await e.chat.completions.create({ ...base, response_format: { type: "json_object" } });
    return r.choices[0].message.content;
  }
}

function callLLM(mode, req) {
  return mode === "gemini" ? callGemini(req) : callQwen(mode, req);
}

// ---------------------------------------------------------------- ask
async function runAgent(question, mode) {
  let r = JSON.parse(B.start(question, mode));
  while (r.type === "llm") {
    let text;
    try {
      text = await callLLM(mode, r);
    } catch (e) {
      B.cancel(r.session);
      throw e instanceof LLMUnavailable ? e : new LLMUnavailable(String(e.message || e));
    }
    r = JSON.parse(B.step(r.session, String(text ?? "")));
  }
  if (r.type === "error") return { action: "error", category: "", text: `The model's reply could not be used: ${r.message}`, backend: mode, steps: [] };
  return r.answer;
}

async function ask(ev) {
  if (ev) ev.preventDefault();
  const text = q.value.trim();
  if (!text || !B || busy) return;
  busy = true; go.disabled = true;
  const mode = modeSel.value;
  const t0 = performance.now();
  out.innerHTML = `<p class="sub">Working${mode === "rules" ? "" : ` with ${esc(labelOf(mode))}`}…</p>`;
  let a, note = "";
  const fallback = mode === "gemini" && engine ? engineModel : "rules";
  const otherOptions = () => (fallback === "rules" && mode === "gemini"
    ? (hasGPU ? " For better answers, pick an in-browser Qwen model from the menu (free, runs on your GPU)." : "")
    : "");
  try {
    if (mode === "gemini" && geminiLimit) throw new GeminiLimitReached(geminiLimit);
    a = await runAgent(text, mode);
  } catch (e) {
    note = e instanceof GeminiLimitReached
      ? `${e.message} This answer comes from ${labelOf(fallback)} instead.${otherOptions()}`
      : `${labelOf(mode)} was not available (${e.message}), so this was answered by ${labelOf(fallback)}.${otherOptions()}`;
    try { a = await runAgent(text, fallback); } catch (e2) { a = { action: "error", text: String(e2.message || e2), steps: [] }; }
  }
  if (!note && mode === "gemini" && geminiLeft && (geminiLeft.requests_left <= 6 || geminiLeft.tokens_left <= 5000)) {
    note = "Heads up: you're close to today's Gemini allowance on this site. After that, answers come from the in-browser options until midnight Eastern time.";
  }
  render(a, note, (performance.now() - t0) / 1000);
  busy = false; go.disabled = false;
}

function labelOf(mode) {
  if (mode === "gemini") return "Gemini";
  if (mode === "rules") return "the no-LLM rules agent";
  return QWEN[mode] ? QWEN[mode].id.split("-q4")[0] : mode;
}

function render(a, note, secs) {
  let h = note ? `<p class="note">${esc(note)}</p>` : "";
  h += `<span class="pill ${esc(a.action)}">${esc(a.action)}</span>`;
  if (a.category) h += `<span class="pill">${esc(a.category)}</span>`;
  if (a.backend) h += `<span class="pill">${esc(a.backend)}</span>`;
  h += `<p class="answer">${esc(a.text)}</p>`;
  if (a.uncertainty) h += `<h3>Uncertainty</h3><p>${esc(a.uncertainty)}</p>`;
  if (a.steps && a.steps.length) h += `<h3>Steps</h3><ol>${a.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>`;
  if (a.dataset_names && a.dataset_names.length) h += `<h3>Datasets used</h3><ul>${a.dataset_names.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`;
  if (a.retrieved_names && a.retrieved_names.length) h += `<h3>Catalog search found</h3><ul>${a.retrieved_names.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`;
  if (a.tool) h += `<h3>Tool call</h3><code>${esc(a.tool)}(${esc(JSON.stringify(a.args))})</code>`;
  h += `<p class="sub" style="margin-top:12px">${secs.toFixed(1)}s${a.llm_calls ? ` · ${a.llm_calls} LLM call${a.llm_calls > 1 ? "s" : ""}` : ""}</p>`;
  out.innerHTML = h;
  draw(a.map);
}

// ---------------------------------------------------------------- start up
function fillModes() {
  const opts = [];
  if (cfg.relay_url) opts.push(["gemini", "Gemini (fastest, most accurate)"]);
  for (const [k, v] of Object.entries(QWEN)) opts.push([k, v.label]);
  opts.push(["rules", "No-LLM rules agent (instant)"]);
  for (const [v, t] of opts) {
    const o = document.createElement("option");
    o.value = v; o.textContent = t;
    if (!hasGPU && QWEN[v]) { o.disabled = true; o.textContent += " (no WebGPU here)"; }
    modeSel.appendChild(o);
  }
  modeSel.value = cfg.relay_url ? "gemini" : "rules";
}

modeSel.addEventListener("change", () => {
  const m = modeSel.value;
  if (QWEN[m] && !(engine && engineModel === m)) {
    setStatus(`${esc(QWEN[m].id)} will download to your browser on the first question (cached after that).`);
  }
});

const ex = $("ex");
EXAMPLES.forEach((t) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = t;
  b.onclick = () => { q.value = t; ask(); };
  ex.appendChild(b);
});
$("f").onsubmit = ask;

(async function init() {
  cfg = await fetch("config.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  try {
    const adapter = navigator.gpu && (await navigator.gpu.requestAdapter());
    hasGPU = Boolean(adapter);
    hasF16 = Boolean(adapter && adapter.features.has("shader-f16"));
  } catch { hasGPU = false; }
  fillModes();
  try {
    const py = await loadPyodide();
    setStatus("Loading pandas and numpy…");
    await py.loadPackage(["numpy", "pandas"]);
    setStatus("Loading the agent and the data snapshot for Essex, Hudson, Middlesex and Union counties…");
    const zip = await fetch("agent.zip").then((r) => r.arrayBuffer());
    py.unpackArchive(zip, "zip", { extractDir: "/home/pyodide/app" });
    py.runPython("import sys; sys.path.insert(0, '/home/pyodide/app')");
    B = py.pyimport("essex_agent.browser");
    bounds = L.geoJSON(JSON.parse(B.boundaries()), {
      style: { color: "#1f5fa8", weight: 1, fillOpacity: 0.04 },
      onEachFeature: (f, l) => l.bindTooltip(f.properties.municipality),
    }).addTo(map);
    q.disabled = false; go.disabled = false;
    setStatus(cfg.relay_url ? "Ready. Gemini answers by default; the menu has in-browser and no-LLM options."
      : "Ready. Pick an in-browser model from the menu, or use the no-LLM rules agent.");
    window.__agentReady = true;
  } catch (e) {
    setStatus(`The agent failed to load: ${esc(e.message || e)}`);
    window.__agentError = String(e);
  }
})();
