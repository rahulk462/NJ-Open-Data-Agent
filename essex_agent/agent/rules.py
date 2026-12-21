"""No-LLM baseline: keyword classifier and planner.

This is deliberately simple and transparent. It is both the baseline in the
benchmark and the fallback the web demo uses when no LLM is configured.
"""
from __future__ import annotations

import re

from essex_agent import places

SCOPE = "Essex, Hudson, Middlesex and Union counties, NJ"
WHICH_PLACE = "Which town do you mean (or which county: Essex, Hudson, Middlesex or Union)?"

CATEGORIES = ["lookup", "spatial", "comparison", "needs_clarification", "out_of_scope"]

UNAVAILABLE = {
    r"\bcrime|\bcrimes\b|\bsafe(st|ty)?\b|\bmurder|\bpolice|\bshooting|\bburglar": "crime data (NJ State Police UCR) is not loaded",
    r"\bschools?\b|test scores?|graduation|\bstudents?\b|\bteachers?\b|\bsat\b": "school performance data is not loaded",
    r"property tax|\btax(es)? rate|\bbudget|\bspending\b|\bdebt\b|tax bill": "municipal budget and tax data is not loaded",
    r"covid|vaccin|hospital|asthma|\bhealth\b|overdose": "health data is not loaded",
    r"ridership|\bdelay|on[- ]time|real[- ]time|next (bus|train)|\blate\b|\briders\b": "real-time and ridership data is not loaded",
    r"weather|flood|air quality|pollution|temperature": "environmental data is not loaded",
    r"\bvoters?\b|\belection|\bvoted?\b|mayor|council member": "election data is not loaded",
    r"restaurants?|businesses|\bjobs? (openings|available)|zillow|\brents? (today|now)|for sale|listing": "business and listings data is not loaded",
}
PREDICTIVE = r"\bwill\b.*\b(20[3-9]\d|future|next year|be in)\b|\bforecast|\bpredict|\bproject(ed|ion)\b|\bin 20[3-9]\d\b"
OPINION = r"\bbest\b|\bworst\b|\bnicest\b|\bshould i\b|\brecommend\b|\bwhere should\b|\bprettiest\b|\bmost fun\b"
OTHER_COUNTY_HINT = r"(?<!west )\bnew york\b|\bnyc\b|\bmanhattan\b|\bphiladelphia\b|\bpennsylvania\b|\bconnecticut\b"

MEASURE_PATTERNS = [
    (r"population density|people per square mile|per square mile|\bdens(e|ity|ely)\b", "population_density"),
    (r"median age", "median_age"),
    (r"per capita income", "per_capita_income"),
    (r"median (gross )?rent|\brent\b", "median_rent"),
    (r"home value|house value|value of (a )?homes?|home prices?|house prices?", "median_home_value"),
    (r"household income|median income|\bincome\b|\bearn", "median_household_income"),
    (r"poverty|\bpoor\b", "poverty"),
    (r"(without|no|don't have|do not have) (a )?(car|vehicle)|car-free|zero-car|carless", "no_vehicle_households"),
    (r"commut\w* (by|on|using) (public )?transit|transit commut|take (public )?transit to work|commute by (bus|train)", "transit_commuters"),
    (r"bachelor|college degree|college-educated|college educated|degree", "bachelors_degree"),
    (r"foreign[- ]born|immigrant|born (abroad|outside)", "foreign_born"),
    (r"hispanic|latino|latinx", "hispanic"),
    (r"\bblack\b|african american", "black"),
    (r"\basian\b", "asian"),
    (r"\bwhite\b", "white"),
    (r"unemploy", "unemployment"),
    (r"\brenters?\b|\brent(ed|ing)\b|renter-occupied", "renters"),
    (r"homeowner|owner-occupied|own their home", "homeowners"),
    (r"housing units|\bhomes\b|dwellings|housing stock", "housing_units"),
    (r"\bseniors?\b|65|older adults|elderly|retirees|aged 65", "seniors"),
    (r"\bchildren\b|\bkids\b|under 18|minors|youth", "children"),
    (r"population|people|residents|\blive\b|inhabitants|how big|populous", "population"),
]
WALK = (r"walkab|walk ?score|pedestrian[- ]friendly|\beasy to (walk|get around)|\bwalk(ing)? everywhere|"
        r"get(ting)? around (without|on foot|by foot|car[- ]free)|\bon foot\b|car[- ]free (living|life|lifestyle)|"
        r"(place|town|neighbou?rhood|area) to live without (a |owning a )?(car|vehicle)|"
        r"(live|living|manage|get by) (there |here )?without (a |owning a )?(car|vehicle)")
RIDE = r"\bRIDE\b|\bMCAT\b|\bM-?[17]\b"          # case-sensitive: "RIDE", "MCAT", "M1", "M7"
RIDE_LC = r"\bshuttles?\b|\bride shuttle"
FACILITY_PATTERNS = [
    (r"\blibrar(y|ies)\b", "library"),
    (r"food pantr|food banks?\b|soup kitchen|emergency food", "food_pantry"),
    (r"supermarket", "supermarket"),
    (r"grocer|bodega|corner stores?", "grocery_or_bodega"),
    (r"farm(ers)? markets?|farm stands?|u-?pick", "farm_market"),
    (r"(congregate|senior) meal|meal sites?|senior lunch", "senior_meal_site"),
    (r"senior (citizen )?cent(er|re)s?|offices? on aging", "senior_center"),
    (r"community cent(er|re)s?", "community_center"),
    (r"county parks?|\bparks\b|open space|nearest park|closest park|\bgreenway", "county_park"),
    (r"town halls?|municipal (halls?|buildings?)|borough halls?|city halls?", "municipal_hall"),
]
GROWTH = r"\bgrow|\bgrew\b|growth|declin|\bshrank\b|\bshrink|\bchange(d)?\b|\bgain|\blost\b|\badded\b"
PCT = r"percent|%|\bshare\b|proportion|\brate\b|fraction|what part"

WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "an": 1, "half a": 0.5, "half": 0.5,
            "a half": 0.5, "a quarter": 0.25, "quarter": 0.25, "a quarter of a": 0.25, "quarter of a": 0.25,
            "one quarter": 0.25, "one half": 0.5, "a third of a": 1 / 3}


def find_measure(q: str) -> str | None:
    ql = q.lower()
    for pat, m in MEASURE_PATTERNS:
        if re.search(pat, ql):
            return m
    return None


def parse_radius(q: str) -> float | None:
    ql = q.lower().replace("-", " ")
    num = r"(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)"  # fractions: "1/2 mile", "1 1/2 miles"
    m = re.search(num + r"\s*(?:of an?\s+)?(miles?|mi\b)", ql)
    if m and int(m.group(3)):
        return round(int(m.group(1) or 0) + int(m.group(2)) / int(m.group(3)), 4)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(miles?|mi\b)", ql)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(feet|ft\b)", ql)
    if m:
        return round(float(m.group(1)) / 5280, 4)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(meters|metres|m\b)", ql)
    if m:
        return round(float(m.group(1)) / 1609.344, 4)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?)", ql)
    if m:
        return round(float(m.group(1)) / 1.609344, 4)
    for w in sorted(WORD_NUM, key=len, reverse=True):
        if re.search(r"\b" + w + r"\s+(of a\s+)?miles?\b", ql):
            return WORD_NUM[w]
    if re.search(r"\b(\d+|ten|five|fifteen)\s*(minute|min)\s*walk", ql):
        mm = re.search(r"\b(\d+)\s*(minute|min)", ql)
        mins = float(mm.group(1)) if mm else 10.0
        return round(mins / 20, 3)  # 3 mph walking speed
    return None


def find_n(q: str) -> int:
    m = re.search(r"\btop (\d+|three|five|two|ten)\b|\b(\d+|three|five|two|ten) (?:[a-z]+ )?(towns|municipalities|places)", q.lower())
    if not m:
        return 1
    w = m.group(1) or m.group(2)
    return {"two": 2, "three": 3, "five": 5, "ten": 10}.get(w, int(w) if w.isdigit() else 1)


def classify(q: str) -> str:
    plan = plan_rules(q)
    return plan["category"]


def _refuse(reason: str) -> dict:
    return {"category": "out_of_scope", "action": "refuse", "tool": None, "args": {}, "message": reason}


def _clarify(question: str, cat: str = "needs_clarification") -> dict:
    return {"category": "needs_clarification", "action": "clarify", "tool": None, "args": {}, "message": question}


def _answer(cat: str, tool: str, args: dict) -> dict:
    return {"category": cat, "action": "answer", "tool": tool, "args": args, "message": ""}


def plan_rules(q: str) -> dict:
    ql = q.lower()
    munis = places.find_municipalities_in_text(q)
    station = places.find_station_in_text(q)
    other = places.find_other_place_in_text(q)
    counties = places.find_counties_in_text(q)
    vague_county = bool(re.search(r"\bthe county\b|\bcountywide\b|\bcounty-wide\b|\bwhole county\b", ql)) and not counties
    county = bool(counties)
    cplace = f"{counties[0]} County" if counties else None

    # ---- out of scope
    for pat, why in UNAVAILABLE.items():
        if re.search(pat, ql):
            return _refuse(f"I can't answer that: {why}. I can answer questions about population, income, poverty, "
                           "housing, commuting, transit access and walkability in Essex, Hudson, Middlesex and Union counties.")
    if re.search(PREDICTIVE, ql):
        return _refuse("I can't forecast the future; the data covers the 2010 and 2020 censuses and the 2020-2024 ACS.")
    if re.search(OPINION, ql) and not re.search(r"\b(highest|lowest|most|least|largest|smallest)\b", ql):
        return _refuse("That is a matter of opinion. I can give you facts such as income, poverty, transit access, "
                       "walkability or growth.")
    if (other and not munis and not station) or re.search(OTHER_COUNTY_HINT, ql):
        return _refuse(f"{other or 'That place'} is outside the area I cover. This agent only covers {SCOPE}.")

    # ---- clarification
    if places.bare_orange_mentioned(q) and not station:
        return _clarify("Which Orange do you mean: the City of Orange, East Orange, West Orange or South Orange?")
    spatial_words = re.search(r"\bnear\b|\bnearby\b|close to|within|around|walking distance|walk of|next to|\bof (a|any) (bus|train|rail|transit)", ql)
    vague_place = re.search(r"\bnear me\b|\bmy (house|home|neighbou?rhood|street)\b|\baround here\b|\bthis (area|neighbou?rhood|town)\b|\bdowntown\b|\bthe park\b|\bthe hospital\b|\bthe mall\b|\bthe university\b", ql)
    generic_station = re.search(r"\bthe (train |rail |light rail )?(station|stop)\b", ql) and not station
    radius = parse_radius(q)
    measure = find_measure(q)

    # ---- Middlesex County GIS: RIDE shuttle and community facilities
    if re.search(RIDE, q) or re.search(RIDE_LC, ql):
        return _plan_ride(q, ql, munis, counties, vague_place, radius, measure)
    kind = _facility_kind(q, munis)
    if kind:
        return _plan_facility(q, ql, kind, munis, counties, station, vague_place, radius, measure)

    # ---- walkability (for people without a car)
    if re.search(WALK, ql) and not (re.search(r"how many|number of|what (share|percent)|proportion", ql)
                                    and not re.search(r"walkab|walk ?score|pedestrian", ql)):
        if vague_county:
            return _clarify("Which county do you mean: Essex, Hudson, Middlesex or Union?")
        return _plan_walk(q, ql, munis, counties, station, vague_place, generic_station, radius)

    if vague_place and spatial_words:
        return _clarify("Which place exactly? Give a station name, a town, or an address/coordinates, and a distance "
                        "(for example half a mile or one mile).")
    if generic_station and not re.search(r"\bany\b|\ba (bus|train|rail)", ql):
        return _clarify("Which station do you mean (for example Newark Penn, Hoboken Terminal, Journal Square PATH, "
                        "Elizabeth or New Brunswick), and how far: a quarter mile, half a mile or one mile?")
    is_coverage = re.search(r"\b(a|any) (bus stop|bus|train station|rail station|station|transit stop|stop|light rail|path)", ql) \
        and spatial_words
    if spatial_words and (station or is_coverage or re.search(r"center of|centre of|downtown", ql)) and radius is None:
        what = station.name if station else "the stops"
        return _clarify(f"How far from {what} do you mean: a quarter mile, half a mile or one mile?")

    # ---- spatial
    group = "seniors" if measure == "seniors" else ("children" if measure == "children" else "all")
    mode = "any"
    if re.search(r"light rail", ql):
        mode = "light_rail"
    elif re.search(r"\bPATH\b", q):
        mode = "path"
    elif re.search(r"\bbus", ql):
        mode = "bus"
    elif re.search(r"\btrain|\brail|commuter rail", ql):
        mode = "rail"
    if station and radius is not None:
        return _answer("spatial", "population_near", {"location": station.name, "radius_mi": radius, "group": group})
    if is_coverage and radius is not None:
        if not (munis or county):
            return _clarify(WHICH_PLACE)
        return _answer("spatial", "transit_coverage", {"place": munis[0] if munis else cplace, "mode": mode,
                                                         "radius_mi": radius, "group": group})
    if re.search(r"center of|centre of", ql) and munis and radius is not None:
        return _answer("spatial", "population_near", {"location": munis[0], "radius_mi": radius, "group": group})
    m_coord = re.search(r"(40\.\d+)\s*,\s*(-74\.\d+)", q)
    if m_coord:
        if radius is None:
            return _clarify("How far from that point: a quarter mile, half a mile or one mile?")
        return _answer("spatial", "population_near", {"lat": float(m_coord.group(1)), "lon": float(m_coord.group(2)),
                                                        "radius_mi": radius, "group": group})
    if re.search(r"how many .*(bus stops|stops|stations)|number of .*(bus stops|stations|stops)|(bus stops|stations) (are|does)", ql):
        if not (munis or county):
            return _clarify(WHICH_PLACE)
        if re.search(r"light rail", ql):
            mode = "light_rail"
        elif re.search(r"\bPATH\b", q):
            mode = "path"
        elif re.search(r"\b(train|rail|railroad|commuter rail)\b", ql):
            mode = "rail"
        elif re.search(r"\bbus", ql):
            mode = "bus"
        return _answer("spatial", "transit_stops", {"place": munis[0] if munis else cplace, "mode": mode})

    # ---- comparison
    if re.search(r"how many (census )?tracts|number of (census )?tracts|neighbou?rhoods \(tracts\)", ql):
        cond = re.search(r"(above|over|more than|greater than|at least|below|under|less than)\s*\$?(\d[\d,]*\.?\d*)\s*(%|percent|k\b)?", ql)
        if measure and cond:
            from essex_agent.tools import MEASURES
            mm = MEASURES[measure]
            op = ">" if cond.group(1) in ("above", "over", "more than", "greater than") else (
                ">=" if cond.group(1) == "at least" else "<")
            val = float(cond.group(2).replace(",", "")) * (1000 if cond.group(3) == "k" else 1)
            col = ("pct_" + measure) if (mm.denominator and (cond.group(3) in ("%", "percent") or re.search(PCT, ql))) else mm.column
            if vague_county:
                return _clarify("Which county do you mean: Essex, Hudson, Middlesex or Union?")
            args = {"dataset": "acs_tracts", "filters": [{"column": col, "op": op, "value": val}], "agg": "count"}
            if counties:
                args["county"] = counties[0]
            return _answer("comparison", "dataframe_query", args)
    if len(munis) >= 2 or len(counties) >= 2 or (len(munis) == 1 and county and re.search(r"compare|versus|\bvs\b|than|overall", ql)):
        if measure or re.search(GROWTH, ql):
            src, meas, stat = _source(ql, measure)
            if len(munis) >= 2:
                pl = munis
            elif len(counties) >= 2 and not munis:
                pl = [f"{c} County" for c in counties]
            else:
                pl = munis + [cplace]
            return _answer("comparison", "compare_places", {"places": pl, "measure": meas, "source": src, "stat": stat})
    if re.search(r"\bwhich\b|\bwhat (town|municipality|place)\b|\brank|\btop \d|\btop (three|five)|\bmost\b|\bleast\b|"
                 r"\bhighest\b|\blowest\b|\blargest\b|\bsmallest\b|\bfastest\b|\bslowest\b|\bbiggest\b|\bfewest\b", ql) \
            and not munis and (measure or re.search(GROWTH, ql)):
        src, meas, stat = _source(ql, measure)
        low = re.search(r"\blowest\b|\bleast\b|\bsmallest\b|\bfewest\b|\bslowest\b|\byoungest\b|\bshr|\blost\b|\bdeclin", ql)
        args = {"measure": meas, "source": src, "stat": stat, "order": "lowest" if low else "highest", "n": find_n(q)}
        if counties:
            args["county"] = counties[0]
        return _answer("comparison", "rank_municipalities", args)

    # ---- lookup
    if measure or re.search(GROWTH, ql):
        if not munis and not county:
            if vague_county:
                return _clarify("Which county do you mean: Essex, Hudson, Middlesex or Union?")
            return _clarify(WHICH_PLACE)
        place = munis[0] if munis else cplace
        src, meas, stat = _source(ql, measure)
        if src == "decennial":
            return _answer("lookup", "decennial_lookup", {"place": place, "measure": meas})
        return _answer("lookup", "acs_lookup", {"place": place, "measure": meas, "stat": stat})
    if other:
        return _refuse(f"{other} is outside the area I cover. This agent only covers {SCOPE}.")
    return _refuse("I couldn't match that to the data I have (population, income, poverty, housing, commuting, "
                   f"and NJ Transit and PATH stops in {SCOPE}).")


def _plan_walk(q, ql, munis, counties, station, vague_place, generic_station, radius) -> dict:
    places_ = munis + [f"{c} County" for c in counties]
    if vague_place or (generic_station and not station):
        return _clarify("Which town or station do you mean? I can score the walkability of any of the 80 towns in "
                        "Essex, Hudson, Middlesex and Union counties, or the area around a station.")
    if len(places_) >= 2:
        return _answer("comparison", "compare_places", {"places": places_, "measure": "walk_index",
                                                        "source": "walkability"})
    ranking = re.search(r"\bwhich\b|\bwhat (town|municipality|place)s?\b|\brank|\btop \d|\btop (three|five)|\bmost\b|"
                        r"\bleast\b|\bhighest\b|\blowest\b", ql)
    if ranking and not munis and not station:
        low = re.search(r"\bleast\b|\blowest\b|\bworst\b|\bhardest\b", ql)
        meas = "pct_most_walkable" if re.search(r"share|percent|%|proportion", ql) else "walk_index"
        mn = re.search(r"\b(\d+|two|three|four|five|ten)\b(?:\s+[a-z-]+){0,3}\s+(towns|municipalities|places)", ql)
        n = find_n(q) if not mn else {"two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}.get(mn.group(1)) or int(mn.group(1))
        args = {"measure": meas, "source": "walkability", "order": "lowest" if low else "highest", "n": n}
        if counties:
            args["county"] = counties[0]
        return _answer("comparison", "rank_municipalities", args)
    if station:
        return _answer("spatial", "walkability", {"location": station.name, "radius_mi": radius or 0.5})
    if places_:
        if radius is not None and re.search(r"center of|centre of|around|within", ql) and munis:
            return _answer("spatial", "walkability", {"location": munis[0], "radius_mi": radius})
        return _answer("spatial", "walkability", {"place": places_[0]})
    return _clarify(WHICH_PLACE)


def _facility_kind(q: str, munis: list[str]) -> str | None:
    t = q.lower()
    for m in munis:  # "Highland Park" is a town, not a park
        t = t.replace(m.lower(), " ")
    for a in ("highland park", "roselle park", "kendall park", "winfield park"):
        t = t.replace(a, " ")
    for pat, kind in FACILITY_PATTERNS:
        if re.search(pat, t):
            return kind
    return None


def _group(measure: str | None) -> str:
    return "seniors" if measure == "seniors" else ("children" if measure == "children" else "all")


def _plan_ride(q, ql, munis, counties, vague_place, radius, measure) -> dict:
    m = re.search(r"\bM-?([17])\b", q)
    route = f"M{m.group(1)}" if m else None
    if vague_place:
        return _clarify("Which town or RIDE stop do you mean? RIDE shuttles serve New Brunswick, North Brunswick, "
                        "South Brunswick, Cranbury, Monroe, Jamesburg, South Amboy, Sayreville, Old Bridge, South River "
                        "and East Brunswick.")
    place = munis[0] if munis else (f"{counties[0]} County" if counties else None)
    people = re.search(r"\blive|people|residents|seniors|children|\bkids\b|population|how many (older|elderly)", ql)
    detour = re.search(r"detour|deviat|off[- ]route|pick[- ]?up area|service area", ql)
    if people and (radius is not None or detour):
        args = {"radius_mi": radius if radius is not None else 0.75, "group": _group(measure),
                "distance_to": "stops" if re.search(r"\bstops?\b", ql) and not detour else "route"}
        if route:
            args["route"] = route
        if place:
            args["place"] = place
            if re.search(PCT, ql):
                args["stat"] = "percent"
        return _answer("spatial", "ride_shuttle", args)
    if people and radius is None:
        return _clarify("How far from the shuttle: a quarter mile, half a mile, or the 3/4 mile the RIDE shuttle will "
                        "detour to on request?")
    args = {}
    if route:
        args["route"] = route
    if place:
        args["place"] = place
    return _answer("spatial", "ride_shuttle", args)


def _plan_facility(q, ql, kind, munis, counties, station, vague_place, radius, measure) -> dict:
    if vague_place:
        return _clarify("Which place do you mean? Name a Middlesex County town or a station (for example New Brunswick "
                        "or Metuchen station).")
    nearest = re.search(r"\bnearest\b|\bclosest\b|\bnear(by)?\b|\bwithin\b|walking distance|walk of|close to", ql)
    if station and (nearest or radius is not None):
        args = {"kind": kind, "location": station.name}
        if radius is not None:
            args["radius_mi"] = radius
        return _answer("spatial", "middlesex_facilities", args)
    m_coord = re.search(r"(40\.\d+)\s*,\s*(-74\.\d+)", q)
    if m_coord:
        args = {"kind": kind, "lat": float(m_coord.group(1)), "lon": float(m_coord.group(2))}
        if radius is not None:
            args["radius_mi"] = radius
        return _answer("spatial", "middlesex_facilities", args)
    place = munis[0] if munis else (f"{counties[0]} County" if counties else None)
    people = re.search(r"\blive|people|residents|seniors|children|\bkids\b|population|households|share|percent|%", ql)
    if place and people and radius is not None:
        return _answer("spatial", "middlesex_facilities", {"kind": kind, "place": place, "radius_mi": radius,
                                                           "group": _group(measure)})
    if place and people and nearest:
        return _clarify("How far: a quarter mile, half a mile or one mile?")
    if munis and re.search(r"\bnearest\b|\bclosest\b|center of|centre of", ql):
        args = {"kind": kind, "location": munis[0]}
        if radius is not None:
            args["radius_mi"] = radius
        return _answer("spatial", "middlesex_facilities", args)
    return _answer("spatial", "middlesex_facilities", {"kind": kind, "place": place or "Middlesex County"})


def _source(ql: str, measure: str | None) -> tuple[str, str, str]:
    growth = re.search(GROWTH, ql)
    if growth or re.search(r"\b2010\b", ql) or re.search(r"2020 census|census count|decennial", ql):
        if growth:
            meas = "pct_change" if re.search(r"percent|%|fastest|slowest|faster|slower|\brate\b|\bshare\b", ql) else "pop_change"
            if re.search(r"fastest|slowest|faster|slower", ql):
                meas = "pct_change"
        elif measure == "housing_units":
            meas = "housing_units_2020"
        elif re.search(r"\b2010\b", ql):
            meas = "pop_2010"
        else:
            meas = "pop_2020"
        return "decennial", meas, "count"
    meas = measure or "population"
    stat = "percent" if re.search(PCT, ql) and meas not in ("median_age", "median_household_income", "per_capita_income",
                                                             "median_rent", "median_home_value", "population",
                                                             "population_density", "housing_units") else "count"
    if meas in ("poverty", "unemployment") and not re.search(r"how many|number of|count", ql):
        stat = "percent"
    return "acs", meas, stat
