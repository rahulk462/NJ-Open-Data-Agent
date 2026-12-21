"""Load the processed Essex County data snapshot (data/processed/*.csv) for the tools."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from essex_agent.config import DATA_DIR

# ACS medians at or above these values are top-codes ("250,000+" etc.), not real estimates.
ACS_TOPCODE_INCOME = 250001
ACS_TOPCODES = {"median_household_income": 250001, "median_gross_rent": 3501, "median_home_value": 2000001}


def _path(name: str) -> Path:
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. Run: python -m essex_agent.data.fetch")
    return p


@lru_cache(maxsize=None)
def acs(level: str = "municipality") -> pd.DataFrame:
    fname = {"municipality": "acs_municipalities.csv", "tract": "acs_tracts.csv",
             "county": "acs_county.csv"}[level]
    return pd.read_csv(_path(fname), dtype={"geoid": str})


@lru_cache(maxsize=None)
def decennial() -> pd.DataFrame:
    return pd.read_csv(_path("decennial_municipalities.csv"), dtype={"geoid": str})


@lru_cache(maxsize=None)
def gazetteer() -> pd.DataFrame:
    return pd.read_csv(_path("gazetteer_municipalities.csv"), dtype={"GEOID": str})


@lru_cache(maxsize=None)
def blocks() -> pd.DataFrame:
    """2020 blocks with an estimated 65+ and under-18 count.

    Blocks only carry total population in TIGERweb, so age groups are
    apportioned: block pop x the tract's ACS share of that age group. This is an
    estimate and the tools say so.
    """
    b = pd.read_csv(_path("blocks_2020.csv"), dtype={"geoid": str, "tract_geoid": str})
    t = acs("tract")[["geoid", "total_pop", "pop_65_plus", "pop_under_18"]].copy()
    t["share_65"] = (t["pop_65_plus"] / t["total_pop"]).where(t["total_pop"] > 0, 0.0)
    t["share_u18"] = (t["pop_under_18"] / t["total_pop"]).where(t["total_pop"] > 0, 0.0)
    b = b.merge(t[["geoid", "share_65", "share_u18"]].rename(columns={"geoid": "tract_geoid"}),
                on="tract_geoid", how="left")
    b["share_65"] = b["share_65"].fillna(0.0)
    b["share_u18"] = b["share_u18"].fillna(0.0)
    b["pop_65_plus_est"] = b["pop"] * b["share_65"]
    b["pop_under_18_est"] = b["pop"] * b["share_u18"]
    return b


@lru_cache(maxsize=None)
def stops() -> pd.DataFrame:
    return pd.read_csv(_path("transit_stops.csv"), dtype={"stop_id": str})


@lru_cache(maxsize=None)
def boundaries() -> dict:
    return json.loads(_path("municipalities.geojson").read_text())


@lru_cache(maxsize=None)
def manifest() -> dict:
    p = DATA_DIR / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"files": {}}


def source_of(filename: str) -> dict:
    return manifest().get("files", {}).get(filename, {})


# EPA National Walkability Index categories (index 1-20), as EPA publishes them.
WALK_CATEGORIES = [(5.75, "least walkable"), (10.5, "below average walkability"),
                   (15.25, "above average walkability"), (20.0, "most walkable")]


def walk_category(v: float) -> str:
    for cut, name in WALK_CATEGORIES:
        if v <= cut:
            return name
    return WALK_CATEGORIES[-1][1]


@lru_cache(maxsize=None)
def walkability() -> pd.DataFrame:
    """EPA walkability by block group (2010 geography), with 2020 population from the blocks inside each."""
    return pd.read_csv(_path("walkability_blockgroups.csv"), dtype={"bg_geoid": str})


@lru_cache(maxsize=None)
def blocks_walk() -> pd.DataFrame:
    """2020 blocks with the walkability fields of the EPA block group that contains them."""
    b = blocks()
    if "walk_bg" not in b.columns:
        raise FileNotFoundError("blocks_2020.csv has no walk_bg column. Run: python -m essex_agent.data.fetch --only walkability")
    w = walkability()[["bg_geoid", "walk_index", "intersection_rank", "transit_distance_rank", "job_mix_rank"]]
    return b.assign(walk_bg=b["walk_bg"].astype(str)).merge(w, left_on="walk_bg", right_on="bg_geoid", how="left")


def _walk_summary(b: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """Population-weighted walkability of the blocks grouped by key (vectorized: no groupby.apply)."""
    w = pd.DataFrame({"key": key, "pop": b["pop"], "walk_bg": b["walk_bg"]})
    for c in ("walk_index", "intersection_rank", "transit_distance_rank", "job_mix_rank"):
        w[c] = b[c] * b["pop"]
    w["most"] = b["pop"].where(b["walk_index"] > 15.25, 0)
    w["least"] = b["pop"].where(b["walk_index"] <= 5.75, 0)
    g = w.groupby("key")
    s = g.sum(numeric_only=True)
    pop = s["pop"].where(s["pop"] > 0)
    out = pd.DataFrame({c: s[c] / pop for c in ("walk_index", "intersection_rank", "transit_distance_rank", "job_mix_rank")})
    out["pct_most_walkable"] = 100 * s["most"] / pop
    out["pct_least_walkable"] = 100 * s["least"] / pop
    out["pop_2020"] = s["pop"]
    out["block_groups"] = g["walk_bg"].nunique()
    return out


@lru_cache(maxsize=None)
def walkability_munis() -> pd.DataFrame:
    """Population-weighted walkability for each municipality and county ('X County'), 2020 block populations."""
    b = blocks_walk()
    bm = b.dropna(subset=["municipality"])
    m = _walk_summary(bm, bm["municipality"])
    county_of = acs("municipality").set_index("municipality")["county"]
    m.insert(0, "county", m.index.map(county_of))
    c = _walk_summary(b, b["county"] + " County")
    c.insert(0, "county", [x[: -len(" County")] for x in c.index])
    return pd.concat([m, c]).rename_axis("municipality").reset_index()


# Middlesex County open GIS data (python -m essex_agent.data.fetch --only middlesex)
@lru_cache(maxsize=None)
def ride_stops() -> pd.DataFrame:
    """RIDE community shuttle stops (routes M1 and M7) with weekday timetable summaries."""
    return pd.read_csv(_path("ride_shuttle_stops.csv"))


@lru_cache(maxsize=None)
def ride_routes() -> dict:
    """RIDE shuttle route lines (GeoJSON LineStrings with a 'route' property)."""
    return json.loads(_path("ride_shuttle_routes.geojson").read_text())


@lru_cache(maxsize=None)
def facilities() -> pd.DataFrame:
    """Community facilities from the Middlesex County open data portal (one row per site, with 'kind')."""
    return pd.read_csv(_path("middlesex_facilities.csv"))
