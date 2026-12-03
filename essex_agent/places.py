"""Resolve place names in questions: municipalities, transit stations, the county."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from essex_agent.config import MUNICIPALITY_ALIASES, OTHER_NJ_PLACES
from essex_agent.data import store

COUNTY_WORDS = ["essex county", "the county", "essex", "countywide", "county-wide", "whole county"]


def norm(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    s = re.sub(r"\bst\b", "street", s)
    s = re.sub(r"\bave\b", "avenue", s)
    s = re.sub(r"\bstn\b", "station", s)
    return re.sub(r"\s+", " ", s).strip()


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
    n = norm(name)
    n = re.sub(r"\b(township|borough|town|village of|city of the|nj|new jersey)\b", "", n).strip()
    lk = muni_lookup()
    if n in lk:
        return lk[n]
    n2 = re.sub(r"\b(township|borough|town|city|village)\b", "", n).strip()
    if n2 in lk:
        return lk[n2]
    if n in {"city of orange", "orange city"}:
        return "City of Orange"
    return None


def is_county(name: str | None) -> bool:
    return bool(name) and norm(name) in {norm(w) for w in COUNTY_WORDS + ["Essex County, NJ", "essex county nj"]}


def is_other_nj_place(name: str | None) -> bool:
    return bool(name) and norm(name) in {norm(p) for p in OTHER_NJ_PLACES}


@dataclass
class Station:
    name: str          # display name, e.g. "Newark Broad Street"
    lat: float
    lon: float
    mode: str          # rail | light rail
    municipality: str
    stop_names: tuple[str, ...]


_KEY_FIX = {"newark penn station": "penn", "penn station": "penn", "newark broad street": "broad street",
            "newark airport railroad station": "newark airport", "park avenue newark": "park avenue",
            "njpac/centre street": "njpac centre street"}
_DISPLAY = {"penn": "Newark Penn Station", "broad street": "Newark Broad Street",
            "penn light rail": "Newark Penn Station (Light Rail)", "broad street light rail": "Broad Street (Light Rail)",
            "newark airport": "Newark Liberty International Airport Station", "njpac centre street": "NJPAC/Center Street"}


def _station_key(stop_name: str) -> str:
    n = norm(stop_name)
    for suf in [" light rail station", " light rail departure", " light rail arrival"]:
        if n.endswith(suf):
            n = n[: -len(suf)]
    return _KEY_FIX.get(n, n)


@lru_cache(maxsize=None)
def stations() -> dict[str, Station]:
    """Rail and light rail stations keyed by a normalised name ('<name> light rail' when it clashes)."""
    s = store.stops()
    s = s[s["mode"].isin(["rail", "light rail"])]
    rail_keys = {_station_key(n) for n in s.loc[s["mode"] == "rail", "stop_name"]}
    groups: dict[str, list] = {}
    for _, r in s.iterrows():
        key = _station_key(r["stop_name"])
        if r["mode"] == "light rail" and key in rail_keys:
            key = key + " light rail"
        groups.setdefault(key, []).append(r)
    out: dict[str, Station] = {}
    for key, rows in groups.items():
        r0 = max(rows, key=lambda r: r["weekday_trips"])
        disp = _DISPLAY.get(key, key.title())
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
}


def resolve_station(name: str | None) -> Station | None:
    if not name:
        return None
    st = stations()
    for s_ in st.values():  # exact display name, e.g. from a previous answer
        if norm(s_.name) == norm(name):
            return s_
    n = norm(name)
    light = "light rail" in n
    n = re.sub(r"\b(nj transit|train|rail|railroad|light rail)\b", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    for cand in [n, STATION_ALIASES.get(n), re.sub(r" (station|stop)$", "", n),
                 STATION_ALIASES.get(re.sub(r" (station|stop)$", "", n))]:
        if not cand:
            continue
        if light and cand + " light rail" in st:
            return st[cand + " light rail"]
        if cand in st:
            return st[cand]
    return None


def find_station_in_text(text: str) -> Station | None:
    """Find a named station: needs 'station'/'stop' after the name (or a distinctive alias)."""
    t = norm(text)
    keys = sorted(set(stations().keys()) | set(STATION_ALIASES.keys()), key=len, reverse=True)
    for k in keys:
        base = k.replace(" light rail", "")
        pat = r"(?<![a-z])" + re.escape(base) + r"(?: light rail)?(?: train| rail)?(?: station| stop)"
        if k.endswith("station") or k in ("njpac", "newark airport", "newark penn"):
            pat = r"(?<![a-z])" + re.escape(base) + r"(?![a-z])"
        m = re.search(pat, t)
        if m:
            got = resolve_station(m.group(0) + (" light rail" if "light rail" in m.group(0) or k.endswith("light rail") else ""))
            if got:
                return got
    return None


def municipality_centroid(muni: str) -> tuple[float, float]:
    g = store.gazetteer()
    row = g[g["municipality"] == muni].iloc[0]
    return float(row["INTPTLAT"]), float(row["INTPTLONG"])


def find_municipalities_in_text(text: str) -> list[str]:
    """Return canonical municipalities mentioned in text (longest match first, no overlaps)."""
    t = " " + norm(text) + " "
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for alias, canon in sorted(muni_lookup().items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", t):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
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
        if re.search(r"(?<![a-z])" + re.escape(norm(p)) + r"(?![a-z])", t):
            # "Union" alone is too common a word; require a capital U in the original text.
            if p == "Union" and not re.search(r"\bUnion\b(?! County)", text):
                continue
            return p
    return None
