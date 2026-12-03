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
