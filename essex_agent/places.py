"""Resolve place names in questions: municipalities, counties, transit stations.

Scope: Essex, Hudson, Middlesex and Union counties (see config.COUNTIES).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from string import capwords

from essex_agent.config import (CAPITALISED_ONLY, COUNTIES, MUNICIPALITY_ALIASES, MUNICIPALITY_COUNTY,
                                OTHER_NJ_PLACES)
from essex_agent.data import store

# Words that mean "a county" without saying which one. With four counties in scope these need a
# clarifying question unless the town in the question pins the county down.
VAGUE_COUNTY_WORDS = ["the county", "countywide", "county-wide", "whole county", "county"]


def norm(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    s = re.sub(r"\bst\b", "street", s)
    s = re.sub(r"\bave\b", "avenue", s)
    s = re.sub(r"\bstn\b", "station", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Counties
# ---------------------------------------------------------------------------

def resolve_county(name: str | None) -> str | None:
    """'Essex County', 'essex', 'Hudson County, NJ' -> 'Essex' / 'Hudson'. Bare 'Union' is the township."""
    if not name:
        return None
    n = norm(name)
    n = re.sub(r"\b(nj|new jersey)\b", "", n).strip()
    for c in COUNTIES.values():
        cl = c.lower()
        if n in (f"{cl} county", f"county of {cl}") or (n == cl and cl != "union"):
            return c
    return None


def county_display(county: str) -> str:
    return f"{county} County"


def is_county(name: str | None) -> bool:
    return resolve_county(name) is not None


def is_vague_county(name: str | None) -> bool:
    return bool(name) and norm(name) in {norm(w) for w in VAGUE_COUNTY_WORDS}


_COUNTY_TEXT = {
    "Essex": r"\bessex county\b|\bessex\b(?! (fells|street|avenue|light rail))",
    "Hudson": r"\bhudson county\b|\bhudson\b(?! (bergen|river|light rail|street|avenue|yards|place))",
    "Middlesex": r"\bmiddlesex county\b|\bmiddlesex\b(?! (borough|boro\b|avenue|street))",
    "Union": r"\bunion county\b",
}


def find_counties_in_text(text: str) -> list[str]:
    t = norm(text)
    found = []
    for c, pat in _COUNTY_TEXT.items():
        m = re.search(pat, t)
        if m:
            found.append((m.start(), c))
    return [c for _, c in sorted(found)]


def county_of(muni: str) -> str:
    return MUNICIPALITY_COUNTY[muni]


# ---------------------------------------------------------------------------
# Municipalities
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def muni_lookup() -> dict[str, str]:
    """normalised alias -> canonical municipality name."""
    out: dict[str, str] = {}
    for canon, aliases in MUNICIPALITY_ALIASES.items():
        for a in [canon, *aliases]:
            out[norm(a)] = canon
    # "Orange" on its own is ambiguous with East/West/South Orange; handled by resolver.
    out.pop("orange", None)
    for k in ["orange city", "orange township"]:
        out[k] = "City of Orange"
    return out


def resolve_municipality(name: str | None) -> str | None:
    if not name:
        return None
    lk = muni_lookup()
    n = norm(name)
    n = re.sub(r"\b(nj|new jersey)\b", "", n).strip()
    n = re.sub(r"\s*\b(essex|hudson|middlesex|union) county\b\s*", " ", n).strip() or n
    if n in lk:
        return lk[n]
    n1 = re.sub(r"\b(township of|borough of|town of|village of|city of the)\b", "", n).strip()
    if n1 in lk:
        return lk[n1]
    n2 = re.sub(r"\b(township|borough|town|city|village|twp|boro)\b", "", n1).strip()
    if n2 in lk:
        return lk[n2]
    if n in {"city of orange", "orange city"}:
        return "City of Orange"
    return None


def is_other_nj_place(name: str | None) -> bool:
    return bool(name) and norm(name) in {norm(p) for p in OTHER_NJ_PLACES}


def _blank_county_phrases(t: str) -> str:
    """Blank out county names in normalised text so 'Union County' is not read as Union Township."""
    def blank(m):
        return " " * (m.end() - m.start())
    t = re.sub(r"\b(essex|hudson|middlesex|union) county\b", blank, t)
    return re.sub(r"\bmiddlesex\b(?! (borough|boro\b))", blank, t)


def find_municipalities_in_text(text: str) -> list[str]:
    """Return canonical municipalities mentioned in text (longest match first, no overlaps)."""
    t = " " + _blank_county_phrases(norm(text)) + " "
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    caps = {norm(c): c for c in CAPITALISED_ONLY}
    for alias, canon in sorted(muni_lookup().items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", t):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            if alias in caps and not re.search(r"\b" + re.escape(caps[alias]) + r"\b", text):
                continue  # "union", "summit", "clark" in lower case are ordinary words
            taken.append((m.start(), m.end()))
            found.append((m.start(), canon))
    out: list[str] = []
    for _, c in sorted(found):
        if c not in out:
            out.append(c)
    return out


def bare_orange_mentioned(text: str) -> bool:
    """True when 'Orange' appears without East/West/South/City of qualifiers."""
    t = norm(text)
    t = re.sub(r"\b(east|west|south) orange\b", "", t)
    t = re.sub(r"\bcity of orange\b|\borange (city|township)\b", "", t)
    t = re.sub(r"\borange (street|avenue|line|station)\b", "", t)
    return bool(re.search(r"\borange\b", t))


def find_other_place_in_text(text: str) -> str | None:
    t = " " + norm(text) + " "
    for p in sorted(OTHER_NJ_PLACES, key=len, reverse=True):
        pat = (r"(?<![a-z])(?<!north )(?<!hudson )" + re.escape(norm(p))
               + r"(?![a-z])(?! (avenue|street|river|road|light rail|boulevard))")
        if re.search(pat, t):
            return p
    return None


# ---------------------------------------------------------------------------
# Stations (NJ Transit rail, Newark and Hudson-Bergen light rail, PATH)
# ---------------------------------------------------------------------------

@dataclass
class Station:
    name: str          # display name, e.g. "Newark Broad Street"
    lat: float
    lon: float
    mode: str          # rail | light rail | path
    municipality: str
    stop_names: tuple[str, ...]


_KEY_FIX = {"newark penn station": "penn", "penn station": "penn", "newark broad street": "broad street",
            "newark airport railroad station": "newark airport", "park avenue newark": "park avenue",
            "njpac/centre street": "njpac centre street", "edison station": "edison",
            "secaucus upper level": "secaucus junction", "secaucus lower level": "secaucus junction",
            "hoboken terminal": "hoboken", "liberty state park ride": "liberty state park",
            "jersey avenue": "jersey avenue", "port imperial hblr station": "port imperial"}
_DISPLAY = {"penn": "Newark Penn Station", "broad street": "Newark Broad Street",
            "penn light rail": "Newark Penn Station (Light Rail)", "broad street light rail": "Broad Street (Light Rail)",
            "newark airport": "Newark Liberty International Airport Station", "njpac centre street": "NJPAC/Center Street",
            "hoboken": "Hoboken Terminal", "hoboken light rail": "Hoboken Terminal (Light Rail)",
            "secaucus junction": "Secaucus Junction", "jersey avenue": "Jersey Avenue (New Brunswick)",
            "jersey avenue light rail": "Jersey Avenue (Light Rail, Jersey City)",
            "newark path": "Newark Penn Station (PATH)", "mlk drive": "MLK Drive"}
_SUFFIXES = [" light rail station", " light rail departure", " light rail arrival", " light rail sta",
             " hblr station"]


def _station_key(stop_name: str) -> str:
    n = norm(stop_name)
    for suf in _SUFFIXES:
        if n.endswith(suf):
            n = n[: -len(suf)]
    return _KEY_FIX.get(n, n)


@lru_cache(maxsize=None)
def stations() -> dict[str, Station]:
    """Stations keyed by a normalised name. A light rail station whose name clashes with a rail
    station gets ' light rail' appended; PATH stations always get ' path'."""
    s = store.stops()
    s = s[s["mode"].isin(["rail", "light rail", "path"])]
    rail_keys = {_station_key(n) for n in s.loc[s["mode"] == "rail", "stop_name"]}
    groups: dict[str, list] = {}
    for _, r in s.iterrows():
        key = _station_key(r["stop_name"])
        if r["mode"] == "light rail" and key in rail_keys:
            key = key + " light rail"
        elif r["mode"] == "path":
            key = key + " path"
        groups.setdefault(key, []).append(r)
    out: dict[str, Station] = {}
    for key, rows in groups.items():
        r0 = max(rows, key=lambda r: r["weekday_trips"])
        disp = _DISPLAY.get(key) or (capwords(key[:-5]) + " (PATH)" if key.endswith(" path") else capwords(key))
        out[key] = Station(disp, float(r0["lat"]), float(r0["lon"]), r0["mode"], r0["municipality"],
                           tuple(sorted({r["stop_name"] for r in rows})))
    return out


STATION_ALIASES = {
    "newark penn station": "penn", "penn station": "penn", "newark penn": "penn", "penn station newark": "penn",
    "broad street station": "broad street", "newark broad street": "broad street",
    "newark broad street station": "broad street", "newark airport": "newark airport",
    "newark airport station": "newark airport", "newark liberty airport station": "newark airport",
    "airport station": "newark airport", "njpac": "njpac centre street", "njpac/center street": "njpac centre street",
    "center street": "njpac centre street", "centre street": "njpac centre street",
    "hoboken terminal": "hoboken", "secaucus": "secaucus junction", "secaucus junction": "secaucus junction",
    "frank r lautenberg secaucus junction": "secaucus junction", "metropark": "metropark",
    "pavonia newport": "newport", "pavonia/newport": "newport", "wtc": "world trade center",
    "martin luther king drive": "mlk drive",
}
DISTINCTIVE = {"njpac", "newark airport", "newark penn", "secaucus junction", "metropark", "hoboken terminal",
               "journal square", "exchange place"}


def resolve_station(name: str | None) -> Station | None:
    if not name:
        return None
    st = stations()
    for s_ in st.values():  # exact display name, e.g. from a previous answer
        if norm(s_.name) == norm(name):
            return s_
    n = norm(name)
    light = "light rail" in n or "hblr" in n
    path = bool(re.search(r"\bpath\b", n))
    n = re.sub(r"\b(nj transit|train|rail|railroad|light rail|hblr|path)\b", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    base = re.sub(r" (station|stop|terminal)$", "", n) if n != "hoboken terminal" else n
    for cand in [n, STATION_ALIASES.get(n), base, STATION_ALIASES.get(base)]:
        if not cand:
            continue
        order = [cand]
        if light:
            order = [cand + " light rail", cand]
        elif path:
            order = [cand + " path", cand]
        if not resolve_municipality(cand):  # a bare town name means the town, not its PATH/light rail stop
            order += [cand + " light rail", cand + " path"]
        for k in order:
            if k in st:
                return st[k]
    return None


def find_station_in_text(text: str) -> Station | None:
    """Find a named station: needs 'station'/'stop' after the name (or a distinctive alias)."""
    t = norm(text)
    keys = sorted({k.replace(" light rail", "").replace(" path", "") for k in stations()} | set(STATION_ALIASES),
                  key=len, reverse=True)
    for base in keys:
        pat = (r"(?<![a-z])" + re.escape(base)
               + r"(?:(?: light rail| hblr| path)?(?: train| rail)?(?: station| stop| terminal)| path(?![a-z]))")
        if base.endswith("station") or base in DISTINCTIVE:
            pat = r"(?<![a-z])" + re.escape(base) + r"(?![a-z])(?: light rail| hblr| path)?"
        m = re.search(pat, t)
        if m:
            got = resolve_station(m.group(0))
            if got:
                return got
    return None


def municipality_centroid(muni: str) -> tuple[float, float]:
    g = store.gazetteer()
    row = g[g["municipality"] == muni].iloc[0]
    return float(row["INTPTLAT"]), float(row["INTPTLONG"])
