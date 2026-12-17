"""The agent's tools. Each returns a ToolResult with the answer value and its receipts.

Tools never guess: bad arguments raise ToolError with a message the agent can
show (or, for an LLM, use to repair its call).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from essex_agent import places
from essex_agent.config import COUNTIES, SCOPE_NAME
from essex_agent.data import store
from essex_agent.geo import haversine_miles

Z90 = 1.645  # ACS margins of error are published at 90% confidence


class ToolError(ValueError):
    pass


@dataclass
class ToolResult:
    text: str                                  # one-paragraph answer
    value: Any = None                          # number (or list of names for rankings)
    unit: str = ""
    moe: float | None = None
    entities: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)   # catalog ids
    steps: list[str] = field(default_factory=list)
    uncertainty: str = ""
    table: list[dict] = field(default_factory=list)
    map: dict | None = None                    # {"center": [lat, lon], "radius_mi": r, "points": [...], "munis": [...]}

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Measure:
    column: str
    label: str
    kind: str                     # count | median | money_median
    denominator: str | None = None  # for percentages
    pct_label: str = ""


MEASURES: dict[str, Measure] = {
    "population": Measure("total_pop", "total population", "count"),
    "seniors": Measure("pop_65_plus", "residents aged 65 and over", "count", "total_pop", "share of residents aged 65+"),
    "children": Measure("pop_under_18", "residents under 18", "count", "total_pop", "share of residents under 18"),
    "median_age": Measure("median_age", "median age", "median"),
    "median_household_income": Measure("median_household_income", "median household income", "money_median"),
    "per_capita_income": Measure("per_capita_income", "per capita income", "money_median"),
    "poverty": Measure("below_poverty", "people below the poverty line", "count", "poverty_universe", "poverty rate"),
    "no_vehicle_households": Measure("households_no_vehicle", "households without a vehicle", "count", "households",
                                     "share of households without a vehicle"),
    "transit_commuters": Measure("transit_commuters", "workers who commute by public transit", "count",
                                 "workers_16_plus", "share of workers commuting by public transit"),
    "bachelors_degree": Measure("bachelors_or_higher", "adults 25+ with a bachelor's degree or higher", "count",
                                "pop_25_plus", "share of adults 25+ with a bachelor's degree or higher"),
    "foreign_born": Measure("foreign_born", "foreign-born residents", "count", "total_pop", "share of residents born abroad"),
    "hispanic": Measure("hispanic_or_latino", "Hispanic or Latino residents", "count", "total_pop",
                        "share of residents who are Hispanic or Latino"),
    "black": Measure("black_alone", "Black or African American residents", "count", "total_pop",
                     "share of residents who are Black"),
    "white": Measure("white_alone", "White residents", "count", "total_pop", "share of residents who are White"),
    "asian": Measure("asian_alone", "Asian residents", "count", "total_pop", "share of residents who are Asian"),
    "unemployment": Measure("unemployed", "unemployed people", "count", "civilian_labor_force", "unemployment rate"),
    "housing_units": Measure("housing_units", "housing units", "count"),
    "renters": Measure("renter_occupied", "renter-occupied homes", "count", "occupied_units",
                       "share of occupied homes that are rented"),
    "homeowners": Measure("owner_occupied", "owner-occupied homes", "count", "occupied_units",
                          "share of occupied homes that are owner-occupied"),
    "median_rent": Measure("median_gross_rent", "median gross rent", "money_median"),
    "median_home_value": Measure("median_home_value", "median home value", "money_median"),
    "population_density": Measure("total_pop", "population density", "density"),
}

DECENNIAL_MEASURES = {
    "pop_2010": "2010 census population",
    "pop_2020": "2020 census population",
    "housing_units_2020": "2020 census housing units",
    "pop_change": "population change 2010 to 2020",
    "pct_change": "percent population change 2010 to 2020",
}
_DEC_COL = {"pop_2010": "pop_2010", "pop_2020": "pop_2020", "housing_units_2020": "housing_units_2020",
            "pop_change": "pop_change_2010_2020", "pct_change": "pct_change_2010_2020"}

GROUPS = {"all": ("pop", "people"), "seniors": ("pop_65_plus_est", "residents aged 65+"),
          "children": ("pop_under_18_est", "residents under 18")}
DENOM_LABEL = {"total_pop": "all residents", "poverty_universe": "people whose poverty status is known",
               "households": "all households", "workers_16_plus": "workers aged 16+", "pop_25_plus": "adults aged 25+",
               "civilian_labor_force": "the civilian labor force", "occupied_units": "occupied homes"}
MODES = {"any": None, "bus": ["bus"], "rail": ["rail"], "light_rail": ["light rail"], "path": ["path"],
         "train": ["rail", "light rail", "path"]}
OUTSIDE = f"is outside the covered area; this agent only covers {SCOPE_NAME}."
WHICH_COUNTY = ("Which county do you mean: Essex, Hudson, Middlesex or Union? (This agent covers those four; "
                "the county is ambiguous.)")


def _county_or_none(place: str | None) -> str | None:
    """'Essex County' -> 'Essex'; raises a clarifying ToolError for a bare 'the county'."""
    if places.is_vague_county(place):
        raise ToolError(WHICH_COUNTY)
    return places.resolve_county(place)


def _check_county_arg(county: str | None) -> str | None:
    """Optional county filter for ranking/query tools: None or 'all' means all four counties."""
    if county is None or str(county).strip().lower() in ("", "all", "any", "none", "all counties"):
        return None
    c = places.resolve_county(county) or places.resolve_county(f"{county} County")
    if c is None:
        if places.is_other_nj_place(county) or places.is_other_nj_place(f"{county} County"):
            raise ToolError(f"{county} {OUTSIDE}")
        raise ToolError(f"county must be one of {', '.join(COUNTIES.values())} (or omitted for all four)")
    return c


def _scope_label(county: str | None) -> str:
    return f"{county} County" if county else "Essex, Hudson, Middlesex and Union counties"


def _fmt(v: float, kind: str = "count") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if kind == "money_median":
        return "$" + f"{v:,.0f}"
    if kind == "pct":
        return f"{v:.1f}%"
    if kind in ("median", "walk"):
        return f"{v:.1f}"
    return f"{v:,.0f}"


def _place_row(df: pd.DataFrame, place: str) -> tuple[pd.Series, str]:
    """Return (row, display name). place may be a municipality or one of the four counties."""
    county = _county_or_none(place)
    if county:
        c = store.acs("county")
        return c[c["county"] == county].iloc[0], f"{county} County"
    muni = _resolve_muni(place)
    row = df[df["municipality"] == muni]
    if row.empty:
        raise ToolError(f"No data row for {muni}")
    return row.iloc[0], muni


def _resolve_muni(place: str | None) -> str:
    muni = places.resolve_municipality(place)
    if muni is None:
        if places.is_other_nj_place(place):
            raise ToolError(f"{place} {OUTSIDE}")
        if place and places.norm(place) == "orange":
            raise ToolError("'Orange' is ambiguous: City of Orange, East Orange, West Orange or South Orange?")
        raise ToolError(f"Unknown municipality in {SCOPE_NAME}: {place!r}")
    return muni


def _land_area(place: str) -> float:
    """Land area in square miles of a municipality or of 'X County'."""
    g = store.gazetteer()
    if place.endswith(" County"):
        return float(g.loc[g["county"] == place[: -len(" County")], "ALAND_SQMI"].sum())
    return float(g.loc[g["municipality"] == place, "ALAND_SQMI"].iloc[0])


def _is_county_name(name: str) -> bool:
    return name.endswith(" County") and name[: -len(" County")] in COUNTIES.values()


def _county_munis(name: str) -> list[str]:
    a = store.acs("municipality")
    return a.loc[a["county"] == name[: -len(" County")], "municipality"].tolist()


def acs_value(row: pd.Series, m: Measure, stat: str, muni: str) -> tuple[float, float | None, str]:
    """(value, moe, kind) for one ACS row. muni is the town or 'X County' (used for land area)."""
    est = float(row[m.column])
    moe = row.get(m.column + "_moe")
    moe = None if moe is None or pd.isna(moe) else float(moe)
    if m.kind == "density":
        area = _land_area(muni)
        return est / area, (moe / area if moe is not None else None), "density"
    if stat == "percent":
        if not m.denominator:
            raise ToolError(f"'{m.label}' has no percentage form")
        den = float(row[m.denominator])
        dmoe = row.get(m.denominator + "_moe")
        dmoe = 0.0 if dmoe is None or pd.isna(dmoe) else float(dmoe)
        p = est / den if den else float("nan")
        nm = moe or 0.0
        under = nm ** 2 - (p ** 2) * dmoe ** 2
        if under < 0:  # Census guidance: use the ratio formula instead
            under = nm ** 2 + (p ** 2) * dmoe ** 2
        pmoe = math.sqrt(under) / den if den else float("nan")
        return 100 * p, 100 * pmoe, "pct"
    return est, moe, m.kind


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def acs_lookup(place: str, measure: str, stat: str = "count") -> ToolResult:
    """One ACS 5-year estimate (with margin of error) for a municipality or one of the four counties."""
    m = MEASURES.get(measure)
    if m is None:
        raise ToolError(f"Unknown measure {measure!r}. Options: {', '.join(MEASURES)}")
    if stat not in ("count", "percent"):
        raise ToolError("stat must be 'count' or 'percent'")
    if stat == "percent" and not m.denominator:
        stat = "count"
    row, name = _place_row(store.acs("municipality"), place)
    muni = None if _is_county_name(name) else name
    val, moe, kind = acs_value(row, m, stat, name)
    label = m.pct_label if stat == "percent" else m.label
    vintage = row.get("acs_vintage", "2020-2024 ACS 5-year")
    topcoded = m.kind == "money_median" and val >= store.ACS_TOPCODES.get(m.column, float("inf"))
    if topcoded:
        cap = store.ACS_TOPCODES[m.column] - 1
        text = f"The {label} in {name} is above ${cap:,} (the ACS top-code), so no exact figure or margin of error is published."
        unc = f"Top-coded at ${cap:,}+."
    elif kind == "density":
        text = f"{name} has about {val:,.0f} people per square mile of land ({_fmt(row[m.column])} residents)."
        unc = f"Population margin of error ±{_fmt(row.get(m.column + '_moe') or 0)}; land area from the 2020 Gazetteer."
    else:
        unit = "%" if kind == "pct" else ""
        ci = f" (±{_fmt(moe, kind)} at 90% confidence)." if moe is not None else "."
        if kind == "count" and stat == "count" and measure not in ("population",):
            text = f"{name} has {_fmt(val, kind)} {label}" + ci
        else:
            text = f"The {label} in {name} is {_fmt(val, kind)}" + ci
        if kind == "count" and stat == "count" and m.denominator:
            p, pm, _ = acs_value(row, m, "percent", name)
            text += f" That is {p:.1f}% (±{pm:.1f} points) of {DENOM_LABEL.get(m.denominator, m.denominator)}."
        unc = (f"ACS margin of error ±{_fmt(moe, kind)} (90% confidence), so the true value is likely between "
               f"{_fmt(val - moe, kind)} and {_fmt(val + moe, kind)}." if moe is not None else
               "No margin of error: this ACS figure is controlled to official population estimates.")
    datasets = ["acs_municipalities"] + (["municipal_boundaries"] if kind == "density" else [])
    return ToolResult(
        text=text, value=None if topcoded else round(val, 4), unit="%" if kind == "pct" else ("$" if "money" in kind else ""),
        moe=moe, datasets=datasets,
        steps=[f"Resolved place: {name}", f"Looked up {m.column}" + (f" / {m.denominator}" if stat == "percent" else "")
               + f" in the {vintage} table", "Computed the margin of error with the Census Bureau's formula"
               if stat == "percent" else "Used the published margin of error"],
        uncertainty=unc, map={"munis": [muni] if muni else _county_munis(name)})


def decennial_lookup(place: str, measure: str = "pop_2020") -> ToolResult:
    """2010/2020 Decennial Census counts and growth for a municipality or one of the four counties."""
    if measure not in DECENNIAL_MEASURES:
        raise ToolError(f"Unknown measure {measure!r}. Options: {', '.join(DECENNIAL_MEASURES)}")
    d = store.decennial()
    col = _DEC_COL[measure]
    county = _county_or_none(place)
    if county:
        name = f"{county} County"
        d = d[d["county"] == county]
        p10, p20 = d["pop_2010"].sum(), d["pop_2020"].sum()
        vals = {"pop_2010": p10, "pop_2020": p20, "housing_units_2020": d["housing_units_2020"].sum(),
                "pop_change": p20 - p10, "pct_change": round(100 * (p20 - p10) / p10, 2)}
        val = float(vals[measure])
        muni = None
    else:
        row, name = _place_row(d, place)
        val = float(row[col])
        muni = name
    if measure == "pct_change":
        text = f"{name}'s population changed by {val:+.2f}% between the 2010 and 2020 censuses."
    elif measure == "pop_change":
        text = f"{name}'s population changed by {val:+,.0f} people between the 2010 and 2020 censuses."
    else:
        text = f"The {DECENNIAL_MEASURES[measure]} of {name} was {val:,.0f}."
    return ToolResult(text=text, value=val, unit="%" if measure == "pct_change" else "",
                      datasets=["decennial_municipalities"],
                      steps=[f"Resolved place: {name}", f"Read {col} from the 2010/2020 Decennial Census table"],
                      uncertainty="Full census counts: no sampling error (2020 counts include disclosure-avoidance noise).",
                      map={"munis": [muni] if muni else _county_munis(name)})


def _muni_table(source: str, measure: str, stat: str, county: str | None = None
                ) -> tuple[pd.DataFrame, str, str, list[str]]:
    """Value (and MOE) of a measure for every town, optionally only those in one county."""
    if source == "decennial":
        if measure not in DECENNIAL_MEASURES:
            raise ToolError(f"Unknown decennial measure {measure!r}")
        d = store.decennial()
        if county:
            d = d[d["county"] == county]
        df = pd.DataFrame({"municipality": d["municipality"], "county": d["county"], "value": d[_DEC_COL[measure]],
                           "moe": np.nan})
        kind = "pct" if measure == "pct_change" else "count"
        return df, DECENNIAL_MEASURES[measure], kind, ["decennial_municipalities"]
    if source == "walkability" or measure in WALK_MEASURES:
        if measure not in WALK_MEASURES:
            raise ToolError(f"Unknown walkability measure {measure!r}. Options: {', '.join(WALK_MEASURES)}")
        w = store.walkability_munis()
        w = w[~w["municipality"].str.endswith(" County")]
        if county:
            w = w[w["county"] == county]
        df = pd.DataFrame({"municipality": w["municipality"], "county": w["county"], "value": w[measure], "moe": np.nan})
        return df, WALK_MEASURES[measure], ("walk" if measure == "walk_index" else "pct"), \
            ["epa_walkability", "census_blocks_2020"]
    m = MEASURES.get(measure)
    if m is None:
        raise ToolError(f"Unknown measure {measure!r}")
    if stat == "percent" and not m.denominator:
        stat = "count"
    a = store.acs("municipality")
    if county:
        a = a[a["county"] == county]
    rows = []
    kind = m.kind
    for _, r in a.iterrows():
        v, e, kind = acs_value(r, m, stat, r["municipality"])
        rows.append({"municipality": r["municipality"], "county": r["county"], "value": v, "moe": e})
    label = m.pct_label if stat == "percent" else m.label
    ds = ["acs_municipalities"] + (["municipal_boundaries"] if m.kind == "density" else [])
    return pd.DataFrame(rows), label, kind, ds


def rank_municipalities(measure: str, source: str = "acs", stat: str = "count", order: str = "highest",
                        n: int = 1, county: str | None = None) -> ToolResult:
    """Rank the municipalities of one county, or of all four, on a measure. order: highest|lowest."""
    county = _check_county_arg(county)
    if source not in ("acs", "decennial", "walkability"):
        source = "decennial" if measure in DECENNIAL_MEASURES else "acs"
    if measure in DECENNIAL_MEASURES:
        source = "decennial"
    if measure in WALK_MEASURES:
        source = "walkability"
    df, label, kind, ds = _muni_table(source, measure, stat, county)
    asc = order.lower().startswith(("low", "small", "least", "asc", "fewest", "min"))
    df = df.dropna(subset=["value"]).sort_values("value", ascending=asc).reset_index(drop=True)
    n = max(1, min(int(n or 1), len(df)))
    top = df.head(n)
    names = top["municipality"].tolist()
    ties = []
    if kind == "money_median" and source == "acs":
        ties = df.loc[df["value"] >= store.ACS_TOPCODES.get(MEASURES[measure].column, float("inf")),
                      "municipality"].tolist()
    where = "" if county else " ({})"
    lines = [f"{i + 1}. {r.municipality}{where.format(r.county) if where else ''}: {_fmt(r.value, kind)}"
             + (f" (±{_fmt(r.moe, kind)})" if pd.notna(r.moe) else "") for i, r in top.iterrows()]
    word = "lowest" if asc else "highest"
    text = f"Towns in {_scope_label(county)} with the {word} {label}:\n" + "\n".join(lines)
    unc = {"decennial": "Decennial counts have no sampling error.", "walkability": WALK_CAVEAT}.get(source, "")
    if source == "acs" and n >= 1 and len(df) > n:
        a, b = df.iloc[n - 1], df.iloc[n]
        if pd.notna(a.moe) and pd.notna(b.moe):
            se = math.sqrt((a.moe / Z90) ** 2 + (b.moe / Z90) ** 2)
            z = abs(a.value - b.value) / se if se else float("inf")
            sig = "statistically significant" if z > Z90 else "NOT statistically significant"
            unc = (f"The gap between #{n} ({a.municipality}) and #{n + 1} ({b.municipality}) is {sig} at 90% "
                   f"confidence (z = {z:.2f}), so the ranking near the cut-off {'is solid' if z > Z90 else 'could change'}.")
    if len(ties) > 1 and not asc:
        unc += f" Note: {', '.join(ties)} are all top-coded (ACS reports only a lower bound), so their order is unknown."
    return ToolResult(text=text, value=names if n > 1 else names[0], entities=names, unit=kind, datasets=ds,
                      steps=[f"Computed {label} for all {len(df)} municipalities in {_scope_label(county)} ({source.upper()})",
                             f"Sorted {word} first and took the top {n}"],
                      uncertainty=unc.strip(), table=df.round(3).to_dict("records"),
                      map={"munis": names, "choropleth": df[["municipality", "value"]].to_dict("records"), "label": label})


def compare_places(places_: list[str], measure: str, source: str = "acs", stat: str = "count") -> ToolResult:
    """Compare two or more places on one measure, with a significance test for ACS estimates."""
    if not isinstance(places_, list) or len(places_) < 2:
        raise ToolError("compare_places needs a list of at least two places")
    if measure in DECENNIAL_MEASURES:
        source = "decennial"
    if measure in WALK_MEASURES:
        source = "walkability"
    if source not in ("acs", "decennial", "walkability"):
        source = "acs"
    df, label, kind, ds = _muni_table(source, measure, stat)
    if source == "walkability":
        w = store.walkability_munis()
        w = w[w["municipality"].str.endswith(" County")]
        df = pd.concat([df, pd.DataFrame({"municipality": w["municipality"], "value": w[measure], "moe": np.nan})])
    elif source == "acs":
        m = MEASURES[measure]
        st = stat if (stat != "percent" or m.denominator) else "count"
        extra = []
        for _, crow in store.acs("county").iterrows():
            v, e, _ = acs_value(crow, m, st, f"{crow['county']} County")
            extra.append({"municipality": f"{crow['county']} County", "value": v, "moe": e})
        df = pd.concat([df, pd.DataFrame(extra)])
    else:
        d = store.decennial()
        g = d.groupby("county")[["pop_2010", "pop_2020", "housing_units_2020"]].sum()
        g["pop_change_2010_2020"] = g["pop_2020"] - g["pop_2010"]
        g["pct_change_2010_2020"] = (100 * g["pop_change_2010_2020"] / g["pop_2010"]).round(2)
        df = pd.concat([df, pd.DataFrame([{"municipality": f"{c} County", "value": float(g.loc[c, _DEC_COL[measure]]),
                                           "moe": np.nan} for c in g.index])])
    rows = []
    for p in places_:
        c = _county_or_none(p)
        name = f"{c} County" if c else _resolve_muni(p)
        r = df[df["municipality"] == name]
        if r.empty:
            raise ToolError(f"No {source} data for {name}")
        rows.append(r.iloc[0])
    rows_sorted = sorted(rows, key=lambda r: -r.value)
    winner = rows_sorted[0]
    lines = [f"{r.municipality}: {_fmt(r.value, kind)}" + (f" (±{_fmt(r.moe, kind)})" if pd.notna(r.moe) else "")
             for r in rows]
    text = f"{label[:1].upper() + label[1:]}: " + "; ".join(lines) + f". {winner.municipality} is highest."
    if source == "walkability" and measure == "walk_index" and len(rows_sorted) >= 2 \
            and rows_sorted[0].value - rows_sorted[1].value < 1:
        text += " The gap is under 1 point on the 1-20 scale, which is small."
    unc = WALK_CAVEAT if source == "walkability" else "Decennial counts have no sampling error."
    if source == "acs" and len(rows_sorted) >= 2:
        a, b = rows_sorted[0], rows_sorted[1]
        if pd.notna(a.moe) and pd.notna(b.moe):
            se = math.sqrt((a.moe / Z90) ** 2 + (b.moe / Z90) ** 2)
            z = abs(a.value - b.value) / se if se else float("inf")
            if z > Z90:
                unc = f"The difference between {a.municipality} and {b.municipality} is statistically significant at 90% confidence (z = {z:.2f})."
            else:
                unc = (f"The difference between {a.municipality} and {b.municipality} is NOT statistically significant "
                       f"at 90% confidence (z = {z:.2f}); the margins of error overlap.")
                text += " But the difference is within the margins of error."
        else:
            unc = "At least one estimate is top-coded or has no margin of error, so significance cannot be tested."
    muni_names = [r.municipality for r in rows if not _is_county_name(r.municipality)]
    return ToolResult(text=text, value=winner.municipality, entities=[winner.municipality], unit=kind, datasets=ds,
                      steps=[f"Looked up {label} for {', '.join(r.municipality for r in rows)}",
                             "Compared estimates and tested the difference using the margins of error"],
                      uncertainty=unc, table=[{"place": r.municipality, "value": r.value, "moe": r.moe} for r in rows],
                      map={"munis": muni_names})


def _resolve_location(location: str | None, lat: float | None, lon: float | None) -> tuple[float, float, str, list[str]]:
    if lat is not None and lon is not None:
        lat, lon = float(lat), float(lon)
        if not _point_in_scope(lat, lon):
            raise ToolError(f"That point {OUTSIDE}")
        return lat, lon, f"({lat:.5f}, {lon:.5f})", []
    if not location:
        raise ToolError("A location (station name, town, or lat/lon) is required.")
    st = places.resolve_station(location)
    if st:
        if st.mode == "path":
            return st.lat, st.lon, st.name.replace(" (PATH)", "") + " PATH station", ["nj_transit_stops"]
        nm = st.name if "station" in st.name.lower() else f"{st.name} station"
        return st.lat, st.lon, f"{nm} ({st.mode})", ["nj_transit_stops"]
    muni = places.resolve_municipality(location)
    if muni:
        la, lo = places.municipality_centroid(muni)
        return la, lo, f"the center of {muni} (Census internal point)", ["municipal_boundaries"]
    if places.norm(location) in {"the train station", "train station", "the station", "station", "the bus stop"}:
        raise ToolError(f"Which station? There are {len(places.stations())} rail, light rail and PATH stations "
                        f"in {SCOPE_NAME}.")
    if places.is_other_nj_place(location):
        raise ToolError(f"{location} {OUTSIDE}")
    raise ToolError(f"Could not find a station or town called {location!r} in {SCOPE_NAME}.")


def _point_in_scope(lat: float, lon: float) -> bool:
    from essex_agent.geo import point_in_geojson_geometry
    return any(point_in_geojson_geometry(lon, lat, f["geometry"]) for f in store.boundaries()["features"])


def population_near(location: str | None = None, radius_mi: float = 0.5, group: str = "all",
                    lat: float | None = None, lon: float | None = None) -> ToolResult:
    """People (or seniors/children) living within radius_mi miles of a station, town center or point."""
    if group not in GROUPS:
        raise ToolError(f"group must be one of {list(GROUPS)}")
    try:
        r = float(radius_mi)
    except (TypeError, ValueError):
        raise ToolError("radius_mi must be a number of miles")
    if not 0 < r <= 10:
        raise ToolError("radius_mi must be between 0 and 10 miles")
    la, lo, desc, ds = _resolve_location(location, lat, lon)
    b = store.blocks()
    d = haversine_miles(la, lo, b["lat"].to_numpy(), b["lon"].to_numpy())
    inside = b[d <= r]
    col, glabel = GROUPS[group]
    val = float(inside[col].sum())
    val_out = round(val) if group == "all" else round(val, 1)
    text = (f"About {val:,.0f} {glabel} live within {r:g} mile{'s' if r != 1 else ''} of {desc}"
            f" ({len(inside)} census blocks).")
    unc = "Block interior points are used: a block counts if its center is inside the circle. 2020 census counts."
    if group != "all":
        unc = ("Modelled estimate: 2020 block populations multiplied by each tract's ACS 2020-2024 share of "
               f"{glabel}. Treat it as approximate (roughly ±10-20%). " + unc)
    outside = d.min() > r
    return ToolResult(text=text, value=val_out, datasets=sorted(set(ds + ["census_blocks_2020"] + (
        ["acs_tracts"] if group != "all" else []))),
        steps=[f"Located {desc} at {la:.5f}, {lo:.5f}", f"Measured distance from it to all {len(b):,} 2020 census blocks",
               f"Summed {col} for the {len(inside)} blocks within {r:g} miles"] +
              ([f"Estimated {glabel} using tract-level ACS age shares"] if group != "all" else []),
        uncertainty=unc + (" No block centers fell inside the circle." if outside else ""),
        map={"center": [la, lo], "radius_mi": r, "label": desc})


def transit_stops(place: str, mode: str = "any") -> ToolResult:
    """Count NJ Transit/PATH stops (bus) or stations (rail, light rail, PATH) in a municipality or a county."""
    if mode not in MODES:
        raise ToolError(f"mode must be one of {list(MODES)}")
    s = store.stops()
    county = _county_or_none(place)
    if county:
        name = f"{county} County"
        s = s[s["county"] == county]
    else:
        name = _resolve_muni(place)
        s = s[s["municipality"] == name]
    if MODES[mode]:
        s = s[s["mode"].isin(MODES[mode])]
    if mode in ("rail", "light_rail", "train", "path"):
        keys = sorted({(places._station_key(n), md) for n, md in zip(s["stop_name"], s["mode"])})
        count = len(keys)
        noun = {"rail": "NJ Transit commuter rail stations",
                "light_rail": "light rail stations (Newark Light Rail / Hudson-Bergen Light Rail)",
                "path": "PATH stations", "train": "rail, light rail and PATH stations"}[mode]
        st = places.stations()
        listing = []
        for key, md in keys:
            k2 = key + (" path" if md == "path" else (" light rail" if md == "light rail" and key + " light rail" in st else ""))
            listing.append(st[k2].name if k2 in st else key)
        listing = sorted(set(listing))
        text = f"{name} has {count} {noun}" + (f": {', '.join(listing)}." if count and count <= 12 else ".")
    else:
        count = int(s["stop_id"].nunique())
        noun = "NJ Transit bus stops" if mode == "bus" else "transit stops (NJ Transit bus, rail and light rail, and PATH)"
        text = f"{name} has {count:,} {noun} in the GTFS schedule."
        if mode == "bus":
            text += f" They are served by {len({r for rs in s['routes'].dropna() for r in rs.split(';')})} routes."
    return ToolResult(text=text, value=count, datasets=["nj_transit_stops"],
                      steps=[f"Filtered NJ Transit and PATH GTFS stops to {name}", f"Counted {mode} stops/stations"],
                      uncertainty="Static schedule snapshot; each direction of a bus stop can be a separate stop ID.",
                      map={"points": s[["lat", "lon", "stop_name", "mode"]].head(3000).to_dict("records"),
                           "munis": [name] if not county else []})


def transit_coverage(place: str, mode: str = "any", radius_mi: float = 0.25, group: str = "all") -> ToolResult:
    """Share of a town's residents living within radius_mi of any stop of the given mode."""
    if mode not in MODES:
        raise ToolError(f"mode must be one of {list(MODES)}")
    if group not in GROUPS:
        raise ToolError(f"group must be one of {list(GROUPS)}")
    r = float(radius_mi)
    if not 0 < r <= 5:
        raise ToolError("radius_mi must be between 0 and 5 miles")
    b = store.blocks()
    s = store.stops()
    if MODES[mode]:
        s = s[s["mode"].isin(MODES[mode])]
    county = _county_or_none(place)
    if county:
        name = f"{county} County"
        bb = b[b["county"] == county]
    else:
        name = _resolve_muni(place)
        bb = b[b["municipality"] == name]
    col, glabel = GROUPS[group]
    # nearest-stop distance per block (stops anywhere in the four counties, so border blocks count)
    slat, slon = s["lat"].to_numpy(), s["lon"].to_numpy()
    near = np.zeros(len(bb), dtype=bool)
    blat, blon = bb["lat"].to_numpy(), bb["lon"].to_numpy()
    for i in range(0, len(bb), 500):
        dd = haversine_miles(blat[i:i + 500, None], blon[i:i + 500, None], slat[None, :], slon[None, :])
        near[i:i + 500] = (dd <= r).any(axis=1)
    covered = float(bb.loc[near, col].sum())
    total = float(bb[col].sum())
    pct = 100 * covered / total if total else float("nan")
    mname = {"any": "any transit stop", "bus": "a bus stop", "rail": "a commuter rail station",
             "light_rail": "a light rail station", "path": "a PATH station",
             "train": "a rail, light rail or PATH station"}[mode]
    text = (f"About {pct:.1f}% of {name}'s {glabel} ({covered:,.0f} of {total:,.0f}) live within {r:g} miles of {mname}.")
    unc = "Uses 2020 block interior points and straight-line distance (not walking distance); stops outside Essex, Hudson, Middlesex and Union counties are not included."
    if group != "all":
        unc = "Age group counts are modelled from tract ACS shares. " + unc
    return ToolResult(text=text, value=round(pct, 2), unit="%", datasets=sorted({"census_blocks_2020", "nj_transit_stops"} | (
        {"acs_tracts"} if group != "all" else set())),
        steps=[f"Selected 2020 blocks in {name}", f"Found blocks within {r:g} mi (straight line) of {mode} stops",
               f"Divided covered {glabel} by total"], uncertainty=unc, table=[{"covered": covered, "total": total}],
        map={"munis": [name] if not county else [],
             "points": s[["lat", "lon", "stop_name", "mode"]].head(3000).to_dict("records")})


WALK_MEASURES = {
    "walk_index": "EPA National Walkability Index (1 = least, 20 = most walkable; population-weighted)",
    "pct_most_walkable": "share of residents in the EPA's 'most walkable' block groups (index above 15.25)",
    "pct_least_walkable": "share of residents in the EPA's 'least walkable' block groups (index 5.75 or below)",
}
WALK_CAVEAT = ("The EPA index (Smart Location Database v3) scores each 2010 block group against every US block group "
               "on street intersection density, distance to the nearest transit stop and the mix of jobs and homes, "
               "from 2017-2020 inputs. It does not measure sidewalks, crossings, traffic safety, hills or shops' "
               "opening hours, and no margin of error is published. Town figures weight each block group by its "
               "2020 census population.")


def _walk_components(row) -> str:
    return (f"street intersection density {row['intersection_rank']:.1f}/20, closeness to transit "
            f"{row['transit_distance_rank']:.1f}/20, mix of jobs and homes {row['job_mix_rank']:.1f}/20")


def walkability(place: str | None = None, location: str | None = None, radius_mi: float = 0.5,
                lat: float | None = None, lon: float | None = None) -> ToolResult:
    """How walkable a town, a county, or the area around a station/point is, with car-free context."""
    if not place and not location and (lat is None or lon is None):
        raise ToolError("Give a place (town or county) or a location (station, town center or lat/lon).")
    steps: list[str] = []
    if place and not location and lat is None:
        county = _county_or_none(place)
        name = f"{county} County" if county else _resolve_muni(place)
        w = store.walkability_munis()
        row = w[w["municipality"] == name].iloc[0]
        v = float(row["walk_index"])
        steps += [f"Resolved place: {name}",
                  f"Linked its 2020 census blocks to {int(row['block_groups'])} EPA block groups",
                  "Averaged the walkability index, weighting each block group by its 2020 population"]
        text = (f"{name} scores {v:.1f} out of 20 on the EPA National Walkability Index ({store.walk_category(v)}). "
                f"{row['pct_most_walkable']:.0f}% of residents live in the EPA's most walkable block groups and "
                f"{row['pct_least_walkable']:.0f}% in the least walkable. Sub-scores: {_walk_components(row)}.")
        # car-free context: households without a vehicle (ACS) and residents near a transit stop
        datasets = ["epa_walkability", "census_blocks_2020", "acs_municipalities", "nj_transit_stops"]
        try:
            nv = acs_lookup(name, "no_vehicle_households", "percent")
            cov = transit_coverage(name, "any", 0.25)
            text += (f" For people without a car: {nv.value:.1f}% (±{nv.moe:.1f} points) of households have no vehicle, "
                     f"and {cov.value:.1f}% of residents live within a quarter mile (about a 5-minute walk) of a bus, "
                     f"train, light rail or PATH stop.")
            steps += ["Looked up the share of households without a vehicle (ACS 2020-2024, table B08201)",
                      "Measured the share of residents within 0.25 mi (straight line) of any transit stop"]
        except ToolError:
            pass
        rank = w[~w["municipality"].str.endswith(" County")].sort_values("walk_index", ascending=False)
        if not county:
            pos = int((rank["municipality"] == name).to_numpy().argmax()) + 1
            text += f" It ranks {pos} of {len(rank)} towns in the four counties on the index."
        return ToolResult(text=text, value=round(v, 2), unit="index", datasets=datasets, steps=steps,
                          uncertainty=WALK_CAVEAT, entities=[name],
                          table=[{k: (round(float(row[k]), 2) if k != "municipality" and k != "county" else row[k])
                                  for k in w.columns}],
                          map={"munis": [name] if not county else _county_munis(name),
                               "choropleth": rank[["municipality", "walk_index"]].rename(
                                   columns={"walk_index": "value"}).round(2).to_dict("records"),
                               "label": "EPA walkability index"})
    try:
        r = float(radius_mi)
    except (TypeError, ValueError):
        raise ToolError("radius_mi must be a number of miles")
    if not 0 < r <= 3:
        raise ToolError("radius_mi must be between 0 and 3 miles")
    la, lo, desc, ds = _resolve_location(location or place, lat, lon)
    b = store.blocks_walk()
    d = haversine_miles(la, lo, b["lat"].to_numpy(), b["lon"].to_numpy())
    inside = b[(d <= r) & (b["pop"] > 0)]
    if inside.empty:
        raise ToolError(f"No populated census blocks within {r:g} miles of {desc}; try a larger radius.")
    row = store._walk_summary(inside, pd.Series("x", index=inside.index)).iloc[0]
    v = float(row["walk_index"])
    s = store.stops()
    ns = int((haversine_miles(la, lo, s["lat"].to_numpy(), s["lon"].to_numpy()) <= r).sum())
    text = (f"The area within {r:g} mile{'s' if r != 1 else ''} of {desc} scores {v:.1f} out of 20 on the EPA National "
            f"Walkability Index ({store.walk_category(v)}), averaged over {int(row['pop_2020']):,} residents in "
            f"{int(row['block_groups'])} block groups. {row['pct_most_walkable']:.0f}% of them live in the most walkable "
            f"block groups. Sub-scores: {_walk_components(row)}. There are {ns:,} transit stops in that circle.")
    return ToolResult(text=text, value=round(v, 2), unit="index",
                      datasets=sorted(set(ds + ["epa_walkability", "census_blocks_2020", "nj_transit_stops"])),
                      steps=[f"Located {desc} at {la:.5f}, {lo:.5f}",
                             f"Selected the {len(inside)} populated 2020 census blocks within {r:g} miles",
                             "Averaged the EPA walkability index of their block groups, weighted by population",
                             f"Counted transit stops within {r:g} miles"],
                      uncertainty=WALK_CAVEAT, table=[{k: round(float(v_), 2) for k, v_ in row.items()}],
                      map={"center": [la, lo], "radius_mi": r, "label": desc})


DATAFRAMES = {
    "acs_tracts": lambda: _with_pcts(store.acs("tract")),
    "acs_municipalities": lambda: _with_pcts(store.acs("municipality")),
    "decennial_municipalities": store.decennial,
    "nj_transit_stops": store.stops,
    "walkability_blockgroups": store.walkability,
    "walkability_municipalities": lambda: store.walkability_munis().pipe(
        lambda d: d[~d["municipality"].str.endswith(" County")]),
}
_DF_CATALOG = {"walkability_blockgroups": "epa_walkability", "walkability_municipalities": "epa_walkability"}
OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
       "==": lambda a, b: a == b, "!=": lambda a, b: a != b, "contains": lambda a, b: a.astype(str).str.contains(str(b), case=False)}


def _with_pcts(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for name, m in MEASURES.items():
        if m.denominator:
            df["pct_" + name] = 100 * df[m.column] / df[m.denominator].where(df[m.denominator] > 0)
    return df


def dataframe_query(dataset: str, filters: list[dict] | None = None, agg: str = "count", column: str | None = None,
                    group_by: str | None = None, county: str | None = None) -> ToolResult:
    """Filter a table (optionally to one county) and aggregate: count rows, or sum/mean/median/min/max of a column."""
    if dataset not in DATAFRAMES:
        raise ToolError(f"dataset must be one of {list(DATAFRAMES)}")
    county = _check_county_arg(county)
    df = DATAFRAMES[dataset]()
    steps = [f"Loaded {dataset} ({len(df)} rows)"]
    if county:
        df = df[df["county"] == county]
        steps.append(f"Kept rows in {county} County ({len(df)} left)")
    for f in filters or []:
        c, op, v = f.get("column"), f.get("op", "=="), f.get("value")
        if c not in df.columns:
            raise ToolError(f"Unknown column {c!r} in {dataset}. Columns include: {', '.join(list(df.columns)[:40])}")
        if op not in OPS:
            raise ToolError(f"op must be one of {list(OPS)}")
        if op != "contains" and isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                pass
        df = df[OPS[op](df[c], v).fillna(False)]
        steps.append(f"Kept rows where {c} {op} {v} ({len(df)} left)")
    if agg not in ("count", "sum", "mean", "median", "min", "max"):
        raise ToolError("agg must be count, sum, mean, median, min or max")
    if agg != "count" and (column is None or column not in df.columns):
        raise ToolError(f"agg {agg} needs a valid column")
    if group_by:
        if group_by not in df.columns:
            raise ToolError(f"Unknown group_by column {group_by!r}")
        g = df.groupby(group_by)
        res = g.size() if agg == "count" else getattr(g[column], agg)()
        res = res.sort_values(ascending=False)
        text = "Results:\n" + "\n".join(f"{k}: {v:,.2f}" for k, v in res.head(25).items())
        return ToolResult(text=text, value=res.round(4).to_dict(), datasets=[_DF_CATALOG.get(dataset, dataset)],
                          steps=steps + [f"Grouped by {group_by} and computed {agg}"],
                          uncertainty="Computed on survey estimates; margins of error are not propagated through filters."
                          if dataset.startswith("acs") else "")
    val = float(len(df)) if agg == "count" else float(getattr(df[column], agg)())
    noun = {"acs_tracts": "census tracts", "acs_municipalities": "municipalities",
            "decennial_municipalities": "municipalities", "nj_transit_stops": "transit stops",
            "walkability_blockgroups": "block groups", "walkability_municipalities": "municipalities"}[dataset]
    text = (f"{int(val)} {noun} in {_scope_label(county)} match." if agg == "count"
            else f"The {agg} of {column} is {val:,.2f}.")
    return ToolResult(text=text, value=round(val, 4), datasets=[_DF_CATALOG.get(dataset, dataset)],
                      steps=steps + [f"Computed {agg}"],
                      uncertainty="Computed on survey estimates; margins of error are not propagated through filters."
                      if dataset.startswith("acs") else "")


TOOLS = {
    "acs_lookup": acs_lookup,
    "decennial_lookup": decennial_lookup,
    "rank_municipalities": rank_municipalities,
    "compare_places": compare_places,
    "population_near": population_near,
    "transit_stops": transit_stops,
    "transit_coverage": transit_coverage,
    "dataframe_query": dataframe_query,
    "walkability": walkability,
}
TOOL_CATEGORY = {
    "acs_lookup": "lookup", "decennial_lookup": "lookup", "rank_municipalities": "comparison",
    "compare_places": "comparison", "population_near": "spatial", "transit_stops": "spatial",
    "transit_coverage": "spatial", "dataframe_query": "comparison", "walkability": "spatial",
}


def run_tool(name: str, args: dict) -> ToolResult:
    if name not in TOOLS:
        raise ToolError(f"Unknown tool {name!r}")
    args = dict(args or {})
    if name == "compare_places" and "places" in args:
        args["places_"] = args.pop("places")
    import inspect
    sig = inspect.signature(TOOLS[name])
    clean = {k: v for k, v in args.items() if k in sig.parameters and v is not None}
    try:
        return TOOLS[name](**clean)
    except ToolError:
        raise
    except TypeError as e:
        raise ToolError(f"Bad arguments for {name}: {e}")
