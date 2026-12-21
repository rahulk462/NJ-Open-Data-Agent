"""The agent: classify -> retrieve datasets -> plan a tool call -> run it -> answer with receipts."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from essex_agent import catalog
from essex_agent.agent import rules
from essex_agent.config import MUNICIPALITIES_BY_COUNTY
from essex_agent.tools import DECENNIAL_MEASURES, MEASURES, TOOL_CATEGORY, WALK_MEASURES, ToolError, run_tool

CATEGORY_HELP = """Categories:
- lookup: one number for one town or one county (population, income, poverty, census counts, growth of one town).
- spatial: anything about distance or location: people within a distance of a station or point, number of bus stops or stations in a town, share of residents near transit, how walkable one town, county or station area is (getting around without a car), Middlesex County's RIDE shuttle (routes M1, M7), and Middlesex community facilities (libraries, food pantries, supermarkets, senior centers, county parks): how many, the nearest, or who lives near one.
- comparison: compares or ranks towns or tracts (which town is highest/lowest, compare A and B, how many census tracts meet a condition).
- needs_clarification: answerable in principle but too vague: an unnamed station ("the train station"), no distance for a "near" question, ambiguous "Orange", "near me", no place given, "the county" without saying which.
- out_of_scope: outside Essex, Hudson, Middlesex and Union counties, data that is not loaded (crime, schools, taxes, budgets, health, ridership, live transit, weather, elections), predictions of the future, or opinions."""

TOOL_SPECS = f"""Tools (pick exactly one):
1. acs_lookup(place, measure, stat): one ACS 2020-2024 estimate with margin of error. place = a town or a county ("Essex County", "Hudson County", "Middlesex County", "Union County"). stat = "count" or "percent" (percent = share of the relevant total, e.g. poverty rate, % seniors).
2. decennial_lookup(place, measure): 2010/2020 census counts. measure in {list(DECENNIAL_MEASURES)}. Use for growth/change 2010-2020 (pct_change, pop_change) and census counts.
3. rank_municipalities(measure, source, stat, order, n, county): rank towns. county = "Essex", "Hudson", "Middlesex" or "Union" to rank only that county's towns; omit it to rank all 80 towns of the four counties. source "acs", "decennial" or "walkability"; order "highest" or "lowest"; n = how many to return.
4. compare_places(places, measure, source, stat): compare a list of 2+ towns or counties (e.g. "Hudson County") on one measure; tests if the difference is significant.
5. population_near(location, radius_mi, group): people living within radius_mi miles of a station name, a town center (town name), or lat/lon. For a station, keep its full name with "station" and any "PATH"/"light rail" ("Harrison PATH station"); a bare town name ("Harrison") means the town's center, not its station. group = "all", "seniors" (65+) or "children" (under 18).
6. transit_stops(place, mode): count stops in a town or a county. mode = "bus", "rail" (NJ Transit train stations), "light_rail" (Newark Light Rail and Hudson-Bergen Light Rail), "path" (PATH stations), "train" (rail + light rail + PATH) or "any".
7. transit_coverage(place, mode, radius_mi, group): % of a town's residents within radius_mi of any stop of that mode.
8. dataframe_query(dataset, filters, agg, column, county): filter a table and aggregate. dataset "acs_tracts" (706 census tracts in the four counties), "acs_municipalities" or "walkability_blockgroups" (2,056 EPA block groups; column walk_index). county = "Essex", "Hudson", "Middlesex" or "Union" to keep only that county's rows; omit for all four. filters = list of {{"column","op","value"}} with op in < <= > >= == !=. Percent columns are named pct_<measure> (e.g. pct_poverty, pct_seniors, pct_no_vehicle_households); counts use raw names (total_pop, median_household_income). agg "count" counts rows.

9. walkability(place, location, radius_mi): EPA National Walkability Index (1-20) for a town or county (place), or for the area within radius_mi of a station/town center (location; default 0.5). For a town it also gives the share of households without a car and of residents within a quarter mile of transit. Use for walkable, pedestrian-friendly, getting around without a car.
10. ride_shuttle(place, route, radius_mi, group, distance_to, stat): Middlesex County's RIDE (formerly MCAT) community shuttle, routes "M1" and "M7" (set route only if the question names one). No radius_mi: its stops in a town, the stops and times of a route, or (no args) the routes, fare and rules. With radius_mi: people (group) living within radius_mi of the route line (distance_to "route"; it detours up to 0.75 mi on request) or of its stops (distance_to "stops"); add place and stat "percent" for a town's share.
11. middlesex_facilities(kind, place, location, radius_mi, group): Middlesex County open-data facilities. kind = library, food_pantry, supermarket, grocery_or_bodega, farm_market, senior_meal_site, senior_center, community_center, county_park, municipal_hall. place only: how many in a Middlesex town (or the county). location (station/town/lat-lon) + radius_mi: how many within that distance; location alone: the nearest one. place + radius_mi: % of the place's residents (group) within radius_mi of one. Middlesex County only.

ACS measures: {", ".join(MEASURES)}.
Walkability measures (source "walkability", for rank_municipalities and compare_places): {", ".join(WALK_MEASURES)}.
Distances: "half a mile" = "1/2 mile" = 0.5, "quarter mile" = 0.25, 1000 feet = 0.1894, a 10-minute walk = 0.5.
Towns by county:
""" + "\n".join(f"- {c} County: {', '.join(t)}" for c, t in MUNICIPALITIES_BY_COUNTY.items()) + """
("Short Hills" is in Millburn; "Upper Montclair" is in Montclair; "Iselin" and "Colonia" are in Woodbridge; "Orange" alone is ambiguous; "Union" alone is Union Township, "Union County" is the county; "Middlesex" alone is Middlesex County.)"""

PLANNER_RULES = """You are the planner of an assistant that answers questions about four New Jersey counties (Essex, Hudson, Middlesex and Union) using public data.
Decide ONE action:
- "answer": call exactly one tool with arguments.
- "clarify": the question is too vague to compute (no station named, no distance for a near/within question, ambiguous "Orange", no place given, "the county" without saying which). Put a short clarifying question in "message".
- "refuse": outside Essex, Hudson, Middlesex and Union counties, needs data that is not loaded (crime, schools, taxes, budgets, health, ridership, live transit, weather, elections), asks to predict the future, or asks for an opinion. Explain briefly in "message".
Never invent numbers. Only use the tools.

""" + TOOL_SPECS + """

Examples:
Q: What share of Newark residents are 65 or older?
{"action":"answer","tool":"acs_lookup","args":{"place":"Newark","measure":"seniors","stat":"percent"},"message":""}
Q: Which three Essex towns grew fastest between 2010 and 2020?
{"action":"answer","tool":"rank_municipalities","args":{"measure":"pct_change","source":"decennial","order":"highest","n":3,"county":"Essex"},"message":""}
Q: Which town has the highest median rent?
{"action":"answer","tool":"rank_municipalities","args":{"measure":"median_rent","source":"acs","order":"highest","n":1},"message":""}
Q: How many people live within a quarter mile of the Bay Street station?
{"action":"answer","tool":"population_near","args":{"location":"Bay Street station","radius_mi":0.25,"group":"all"},"message":""}
Q: What is the population within 1/2 mile of Harrison PATH station?
{"action":"answer","tool":"population_near","args":{"location":"Harrison PATH station","radius_mi":0.5,"group":"all"},"message":""}
Q: How many seniors live near the train station?
{"action":"clarify","tool":"","args":{},"message":"Which station, and how far: a quarter mile, half a mile or one mile?"}
Q: What is the violent crime rate in Irvington?
{"action":"refuse","tool":"","args":{},"message":"Crime data is not loaded, so I can't answer that."}
Q: What is the population of Paterson?
{"action":"refuse","tool":"","args":{},"message":"Paterson is in Passaic County, outside the four counties I cover."}
Q: How walkable is Rahway for someone without a car?
{"action":"answer","tool":"walkability","args":{"place":"Rahway"},"message":""}
Q: Which Middlesex towns are least walkable?
{"action":"answer","tool":"rank_municipalities","args":{"measure":"walk_index","source":"walkability","order":"lowest","n":3,"county":"Middlesex"},"message":""}
Q: How many seniors live within 3/4 mile of the M7 shuttle route?
{"action":"answer","tool":"ride_shuttle","args":{"route":"M7","radius_mi":0.75,"group":"seniors","distance_to":"route"},"message":""}
Q: What share of Perth Amboy residents live within half a mile of a food pantry?
{"action":"answer","tool":"middlesex_facilities","args":{"kind":"food_pantry","place":"Perth Amboy","radius_mi":0.5,"group":"all"},"message":""}
Q: How many census tracts in Essex County have more than 20% of households without a car?
{"action":"answer","tool":"dataframe_query","args":{"dataset":"acs_tracts","filters":[{"column":"pct_no_vehicle_households","op":">","value":20}],"agg":"count","county":"Essex"},"message":""}

Reply with one JSON object: {"action": ..., "tool": ..., "args": {...}, "message": ...}."""

CLASSIFIER_SYSTEM = """You classify questions for an assistant that answers questions about Essex, Hudson, Middlesex and Union counties, New Jersey from public data (census, American Community Survey, NJ Transit and PATH stops, Middlesex County GIS: RIDE shuttle and community facilities).
""" + CATEGORY_HELP + """

Examples:
Q: What is the median household income in Bloomfield? -> lookup
Q: How many people live within half a mile of Newark Broad Street station? -> spatial
Q: How many bus stops are in Nutley? -> spatial
Q: Which town has the highest poverty rate? -> comparison
Q: Is Verona older than Cedar Grove? -> comparison
Q: How walkable is Kearny? -> spatial
Q: Which Union County town is the most walkable? -> comparison
Q: Which RIDE shuttle stops are in Sayreville? -> spatial
Q: Where is the nearest library to Metuchen station? -> spatial
Q: How many people live near the station? -> needs_clarification
Q: What is the population of Orange? -> needs_clarification
Q: What is the population of Hoboken? -> lookup
Q: What is the population of Paterson? -> out_of_scope
Q: Which Essex town has the best schools? -> out_of_scope

Reply with JSON: {"category": "<one of lookup, spatial, comparison, needs_clarification, out_of_scope>"}"""

CLASSIFY_SCHEMA = {"type": "object", "properties": {"category": {"type": "string", "enum": rules.CATEGORIES}},
                   "required": ["category"]}

_ARG_PROPS = {
    "place": {"type": "string"}, "places": {"type": "array", "items": {"type": "string"}},
    "measure": {"type": "string", "enum": list(MEASURES) + list(DECENNIAL_MEASURES) + list(WALK_MEASURES)},
    "stat": {"type": "string", "enum": ["count", "percent"]},
    "source": {"type": "string", "enum": ["acs", "decennial", "walkability"]},
    "order": {"type": "string", "enum": ["highest", "lowest"]}, "n": {"type": "integer"},
    "location": {"type": "string"}, "radius_mi": {"type": "number"}, "lat": {"type": "number"}, "lon": {"type": "number"},
    "group": {"type": "string", "enum": ["all", "seniors", "children"]},
    "mode": {"type": "string", "enum": ["any", "bus", "rail", "light_rail", "path", "train"]},
    "county": {"type": "string", "enum": ["Essex", "Hudson", "Middlesex", "Union"]},
    "route": {"type": "string", "enum": ["M1", "M7", "all"]},
    "distance_to": {"type": "string", "enum": ["route", "stops"]},
    "kind": {"type": "string", "enum": ["library", "food_pantry", "supermarket", "grocery_or_bodega", "farm_market",
                                         "senior_meal_site", "senior_center", "community_center", "county_park",
                                         "municipal_hall"]},
    "dataset": {"type": "string", "enum": ["acs_tracts", "acs_municipalities", "decennial_municipalities",
                                           "walkability_blockgroups"]},
    "filters": {"type": "array", "items": {"type": "object", "properties": {
        "column": {"type": "string"}, "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "==", "!="]},
        "value": {"type": "number"}}, "required": ["column", "op", "value"]}},
    "agg": {"type": "string", "enum": ["count", "sum", "mean", "median", "min", "max"]}, "column": {"type": "string"},
}
PLAN_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["answer", "clarify", "refuse"]},
    "tool": {"type": "string", "enum": [""] + list(TOOL_CATEGORY)},
    "args": {"type": "object", "properties": _ARG_PROPS},
    "message": {"type": "string"}}, "required": ["action", "tool", "args", "message"]}


@dataclass
class LLMRequest:
    system: str
    user: str
    schema: dict | None
    max_tokens: int


@dataclass
class AgentConfig:
    backend: str = "rules"      # rules | qwen2.5-1.5b | qwen2.5-3b | gemini | claude
    classify: bool = True       # separate classification step before planning
    retrieval: bool = True      # retrieve catalog entries and show them to the planner
    k: int = 4
    retriever: str = "dense"

    @property
    def name(self) -> str:
        if self.backend == "rules":
            return "rules"
        return f"{self.backend}|cls={'on' if self.classify else 'off'}|ret={'on' if self.retrieval else 'off'}"


@dataclass
class Answer:
    question: str
    action: str                      # answer | clarify | refuse
    category: str
    text: str
    value: object = None
    datasets: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    uncertainty: str = ""
    tool: str | None = None
    args: dict = field(default_factory=dict)
    map: dict | None = None
    table: list = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0
    llm_calls: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Agent:
    def __init__(self, config: AgentConfig | None = None, backend=None):
        self.config = config or AgentConfig()
        self.llm = backend
        if self.llm is None and self.config.backend != "rules":
            from essex_agent.agent.llm import make_backend
            self.llm = make_backend(self.config.backend)

    # -- steps -------------------------------------------------------------
    # Each LLM step is a generator that yields an LLMRequest and is sent back the parsed JSON reply.
    # `ask` drives them with self.llm synchronously; the in-browser demo (essex_agent/browser.py)
    # drives the same generators from JavaScript, so both share one code path.
    def classify_steps(self, q: str):
        if self.config.backend == "rules":
            return rules.classify(q)
        out = yield LLMRequest(CLASSIFIER_SYSTEM, f"Q: {q}", CLASSIFY_SCHEMA, 20)
        c = str(out.get("category", "")).strip()
        return c if c in rules.CATEGORIES else "lookup"

    def retrieve(self, q: str) -> list[dict]:
        return [e for e, _ in catalog.retrieve(q, k=self.config.k, kind=self.config.retriever)]

    def plan_steps(self, q: str, category: str | None, retrieved: list[dict] | None):
        if self.config.backend == "rules":
            return rules.plan_rules(q)
        parts = []
        if retrieved is not None:
            parts.append("Datasets found in the catalog for this question:\n" + catalog.describe(retrieved))
        if category:
            hint = {"out_of_scope": "Classifier says: out_of_scope, so the action should be refuse.",
                    "needs_clarification": "Classifier says: needs_clarification, so the action should be clarify.",
                    "lookup": "Classifier says: lookup (use acs_lookup or decennial_lookup).",
                    "spatial": "Classifier says: spatial (use population_near, transit_stops, transit_coverage, walkability, ride_shuttle or middlesex_facilities).",
                    "comparison": "Classifier says: comparison (use rank_municipalities, compare_places or dataframe_query)."}
            parts.append(hint[category])
        parts.append(f"Q: {q}")
        out = yield LLMRequest(PLANNER_RULES, "\n\n".join(parts), PLAN_SCHEMA, 250)
        out.setdefault("args", {})
        return out

    def classify(self, q: str) -> str:
        return self._drive(self.classify_steps(q))

    def plan(self, q: str, category: str | None, retrieved: list[dict] | None) -> dict:
        return self._drive(self.plan_steps(q, category, retrieved))

    def _drive(self, gen):
        """Run a step generator to completion, answering each LLMRequest with self.llm."""
        reply, err = None, None
        while True:
            try:
                req = gen.throw(err) if err is not None else gen.send(reply)
            except StopIteration as s:
                return s.value
            reply, err = None, None
            try:
                reply = self.llm.complete_json(req.system, req.user, req.schema, max_tokens=req.max_tokens)
            except Exception as e:
                err = e

    # -- main --------------------------------------------------------------
    def ask(self, q: str, category: str | None = None) -> Answer:
        return self._drive(self.ask_steps(q, category))

    def ask_steps(self, q: str, category: str | None = None):
        t0 = time.time()
        calls0 = getattr(self.llm, "calls", 0)
        n = 0  # LLM requests yielded (the browser driver has no self.llm to count calls)

        def calls():
            return max(n, getattr(self.llm, "calls", 0) - calls0)

        cat = None
        if self.config.classify and self.config.backend != "rules":
            if category:
                cat = category
            else:
                n += 1
                cat = yield from self.classify_steps(q)
        retrieved = self.retrieve(q) if self.config.retrieval else None
        try:
            if self.config.backend != "rules":
                n += 1
            plan = yield from self.plan_steps(q, cat, retrieved)
        except Exception as e:  # malformed LLM output counts as a failure
            if type(e).__name__ == "QuotaExhausted":
                raise
            return Answer(q, "error", cat or "lookup", f"The planner failed: {e}", error=str(e),
                          retrieved=[r["id"] for r in retrieved or []], seconds=time.time() - t0,
                          llm_calls=calls())
        ans = self.execute(q, plan, cat, retrieved)
        if ans.action == "error" and self.config.backend != "rules" and ans.tool:
            # one repair attempt: show the model the tool error
            try:
                n += 1
                fix = yield LLMRequest(
                    PLANNER_RULES, f"Q: {q}\n\nYour previous plan {json.dumps(plan)} failed with: {ans.error}\n"
                    "Return a corrected plan.", PLAN_SCHEMA, 250)
                fix.setdefault("args", {})
                ans2 = self.execute(q, fix, cat, retrieved)
                ans2.steps = [f"First tool call failed ({ans.error[:120]}); the planner repaired it"] + ans2.steps
                ans = ans2
            except Exception as e:
                if type(e).__name__ == "QuotaExhausted":
                    raise
        ans.seconds = round(time.time() - t0, 2)
        ans.llm_calls = calls()
        return ans

    def execute(self, q: str, plan: dict, cat: str | None, retrieved: list[dict] | None) -> Answer:
        action = plan.get("action", "answer")
        tool = plan.get("tool") or None
        args = plan.get("args") or {}
        rids = [r["id"] for r in retrieved or []]
        if plan.get("category") and self.config.backend == "rules":
            cat = plan["category"]
        if action == "clarify":
            return Answer(q, "clarify", cat or "needs_clarification",
                          plan.get("message") or "Could you be more specific?", retrieved=rids)
        if action == "refuse":
            return Answer(q, "refuse", cat or "out_of_scope",
                          plan.get("message") or "I can't answer that with the data I have.", retrieved=rids)
        if tool not in TOOL_CATEGORY:
            return Answer(q, "error", cat or "lookup", f"No valid tool chosen ({tool!r}).", error="bad tool",
                          retrieved=rids, args=args)
        args, note = ground_station(q, tool, args)
        try:
            res = run_tool(tool, args)
        except ToolError as e:
            msg = str(e)
            if "outside the covered area" in msg:
                return Answer(q, "refuse", cat or "out_of_scope", msg, tool=tool, args=args, retrieved=rids)
            if "ambiguous" in msg or msg.startswith("Which station"):
                return Answer(q, "clarify", cat or "needs_clarification", msg, tool=tool, args=args, retrieved=rids)
            return Answer(q, "error", cat or TOOL_CATEGORY[tool], f"Tool error: {msg}", error=msg, tool=tool,
                          args=args, retrieved=rids)
        return Answer(q, "answer", cat or TOOL_CATEGORY[tool], res.text, value=res.value, datasets=res.datasets,
                      retrieved=rids, steps=([note] if note else []) + res.steps, uncertainty=res.uncertainty, tool=tool, args=args,
                      map=res.map, table=res.table)


def ground_station(q: str, tool: str, args: dict) -> tuple[dict, str]:
    """If the question names a station but the plan points somewhere else (e.g. the planner sent "Harrison"
    for "Harrison PATH station", which resolves to the town center), use the named station instead."""
    if tool not in ("population_near", "walkability", "middlesex_facilities") or not isinstance(args, dict):
        return args, ""
    if args.get("lat") is not None and args.get("lon") is not None:
        return args, ""
    from essex_agent import places
    named = places.find_station_in_text(q)
    if not named:
        return args, ""
    loc = args.get("location")
    if tool == "walkability" and not loc and args.get("place"):
        if places.resolve_municipality(str(args["place"])) != named.municipality:
            return args, ""  # a station named for context, the question is about another place
        loc = args["place"]
    elif not loc:
        return args, ""
    if places.resolve_station(str(loc)) == named:
        return args, ""
    fixed = {k: v for k, v in args.items() if k != "place"}
    fixed["location"] = named.name
    return fixed, f"The question names {named.name}, so the search is centered on the station, not {loc!r}"


def format_answer(a: Answer) -> str:
    lines = [a.text]
    if a.action == "answer":
        if a.uncertainty:
            lines.append(f"\nUncertainty: {a.uncertainty}")
        lines.append("\nSteps:\n" + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(a.steps)))
        cat = {e["id"]: e["name"] for e in catalog.load_catalog()}
        lines.append("Datasets: " + "; ".join(cat.get(d, d) for d in a.datasets))
        lines.append(f"Tool call: {a.tool}({json.dumps(a.args)})")
    return "\n".join(lines)
