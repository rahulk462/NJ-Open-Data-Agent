"""Build benchmark/questions.jsonl: questions about Essex, Hudson, Middlesex and Union counties with gold answers.

q001-q153 are the original Essex County set (a few re-labelled when the scope grew: Jersey City,
Hoboken and New Brunswick moved from out_of_scope to answerable, and unqualified "which town"
questions now rank all 80 towns of the four counties). q154 onward cover Hudson, Middlesex and Union.

Gold answers are computed HERE, directly from the CSVs in data/processed with
plain pandas. This script deliberately does not import essex_agent's tools, so
a bug in a tool shows up as a wrong answer instead of being copied into the gold.

Each question has:
  id, question, category (lookup|spatial|comparison|needs_clarification|out_of_scope),
  behavior (answer|clarify|refuse), gold_datasets, answer_type (number|entity|entities|none),
  gold, tol (relative tolerance for numbers), how (what was computed), hand_checked (False until Rahul checks)

q200 onward ask about walkability (EPA National Walkability Index), framed for people without a car.
q216 onward use the Middlesex County open GIS data: the RIDE community shuttle (routes M1 and M7) and community
facilities (libraries, food pantries, supermarkets, senior centers).

Run: python benchmark/build_questions.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
OUT = Path(__file__).with_name("questions.jsonl")

acs_m = pd.read_csv(DATA / "acs_municipalities.csv")
acs_c = pd.read_csv(DATA / "acs_county.csv")
acs_t = pd.read_csv(DATA / "acs_tracts.csv", dtype={"geoid": str})
dec = pd.read_csv(DATA / "decennial_municipalities.csv")
gaz = pd.read_csv(DATA / "gazetteer_municipalities.csv")
blk = pd.read_csv(DATA / "blocks_2020.csv", dtype={"tract_geoid": str})
stops = pd.read_csv(DATA / "transit_stops.csv", dtype={"stop_id": str})
walk_bg = pd.read_csv(DATA / "walkability_blockgroups.csv", dtype={"bg_geoid": str})
blk["walk"] = blk["walk_bg"].astype(str).map(walk_bg.set_index("bg_geoid")["walk_index"])

# -- independent helpers ----------------------------------------------------

def dist_mi(lat1, lon1, lat2, lon2):
    R = 3958.7613
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2) - np.radians(lon1)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(h))


tshare = acs_t.set_index("geoid")
blk["s65"] = blk["tract_geoid"].map((tshare["pop_65_plus"] / tshare["total_pop"]).replace([np.inf], np.nan)).fillna(0)
blk["s18"] = blk["tract_geoid"].map((tshare["pop_under_18"] / tshare["total_pop"]).replace([np.inf], np.nan)).fillna(0)
GROUPCOL = {"all": blk["pop"], "seniors": blk["pop"] * blk["s65"], "children": blk["pop"] * blk["s18"]}


COUNTY_NAMES = {f"{c} County": c for c in ["Essex", "Hudson", "Middlesex", "Union"]}


def row(place):
    if place in COUNTY_NAMES:
        return acs_c[acs_c["county"] == COUNTY_NAMES[place]].iloc[0]
    return acs_m[acs_m["municipality"] == place].iloc[0]


def acs(place, col, denom=None):
    r = row(place)
    return float(r[col]) if denom is None else 100.0 * float(r[col]) / float(r[denom])


def density(place):
    if place in COUNTY_NAMES:
        return float(row(place)["total_pop"]) / float(gaz.loc[gaz["county"] == COUNTY_NAMES[place], "ALAND_SQMI"].sum())
    return float(row(place)["total_pop"]) / float(gaz.loc[gaz["municipality"] == place, "ALAND_SQMI"].iloc[0])


def dec_val(place, col):
    if place in COUNTY_NAMES:
        d = dec[dec["county"] == COUNTY_NAMES[place]]
        if col == "pct_change_2010_2020":
            return round(100 * (d.pop_2020.sum() - d.pop_2010.sum()) / d.pop_2010.sum(), 2)
        return float(d[col].sum())
    return float(dec.loc[dec["municipality"] == place, col].iloc[0])


def station(stop_name, feed="rail"):
    # the busiest stop record with that name (a station can have one stop per platform or level)
    r = stops[(stops["stop_name"] == stop_name) & (stops["feed"] == feed)].sort_values("weekday_trips").iloc[-1]
    return float(r["lat"]), float(r["lon"])


def center(muni):
    r = gaz[gaz["municipality"] == muni].iloc[0]
    return float(r["INTPTLAT"]), float(r["INTPTLONG"])


def near(lat, lon, r, group="all"):
    d = dist_mi(lat, lon, blk["lat"].to_numpy(), blk["lon"].to_numpy())
    return float(GROUPCOL[group][d <= r].sum())


def stop_count(place, modes, stations=False):
    s = stops[stops["county"] == COUNTY_NAMES[place]] if place in COUNTY_NAMES else stops[stops["municipality"] == place]
    s = s[s["mode"].isin(modes)]
    if not stations:
        return float(s["stop_id"].nunique())
    names = s["stop_name"].str.replace(r" LIGHT RAIL (DEPARTURE|ARRIVAL)$", "", regex=True)
    return float(names.nunique())


def coverage(place, modes, r, group="all"):
    s = stops if modes is None else stops[stops["mode"].isin(modes)]
    b = blk[blk["county"] == COUNTY_NAMES[place]] if place in COUNTY_NAMES else blk[blk["municipality"] == place]
    g = GROUPCOL[group].loc[b.index]
    hit = np.zeros(len(b), dtype=bool)
    for i in range(len(b)):
        d = dist_mi(b["lat"].iat[i], b["lon"].iat[i], s["lat"].to_numpy(), s["lon"].to_numpy())
        hit[i] = (d <= r).any()
    return 100.0 * float(g[hit].sum()) / float(g.sum())


def muni_series(col, denom=None, src="acs", county=None):
    """One value per town; county=None means all 80 towns of the four counties."""
    if src == "dec":
        d = dec if county is None else dec[dec["county"] == county]
        return d.set_index("municipality")[col].astype(float)
    m = (acs_m if county is None else acs_m[acs_m["county"] == county]).set_index("municipality")
    if col == "density":
        return m["total_pop"] / gaz.set_index("municipality")["ALAND_SQMI"]
    return m[col].astype(float) if denom is None else 100 * m[col] / m[denom]


def rank(col, denom=None, src="acs", order="highest", n=1, county=None):
    s = muni_series(col, denom, src, county).dropna().sort_values(ascending=(order == "lowest"))
    return list(s.index[:n])


def compare(places, col, denom=None, src="acs"):
    s = muni_series(col, denom, src)
    for p in places:
        if p in COUNTY_NAMES:
            s[p] = acs(p, col, denom) if src == "acs" else dec_val(p, col)
    return max(places, key=lambda p: s[p])


def tracts(col, op, val, denom=None, county=None):
    t = acs_t if county is None else acs_t[acs_t["county"] == county]
    v = t[col] if denom is None else 100 * t[col] / t[denom].where(t[denom] > 0)
    return float({">": v > val, "<": v < val, ">=": v >= val}[op].sum())


Q: list[dict] = []


def add(q, cat, behavior="answer", gold=None, atype="number", ds=(), tol=0.005, how="", alt=None):
    if behavior != "answer":
        atype = "none"
    if atype == "number" and gold is not None:
        gold = round(float(gold), 4)
    Q.append({"id": f"q{len(Q) + 1:03d}", "question": q, "category": cat, "behavior": behavior,
              "gold_datasets": sorted(ds), "answer_type": atype, "gold": gold, "tol": tol, "how": how,
              # alt: other defensible answers, as {"gold": value, "datasets": [...]}
              "alt": alt or [],
              "hand_checked": False})


ACS = ["acs_municipalities"]
DEC = ["decennial_municipalities"]

# ===================== LOOKUP (45) =====================
L = "lookup"
add("What is the population of Newark?", L, gold=acs("Newark", "total_pop"), ds=ACS, how="ACS B01003 total_pop, Newark",
    alt=[{"gold": dec_val("Newark", "pop_2020"), "datasets": DEC}])
add("How many people live in Montclair?", L, gold=acs("Montclair", "total_pop"), ds=ACS, how="ACS total_pop",
    alt=[{"gold": dec_val("Montclair", "pop_2020"), "datasets": DEC}])
add("Population of Livingston NJ", L, gold=acs("Livingston", "total_pop"), ds=ACS, how="ACS total_pop",
    alt=[{"gold": dec_val("Livingston", "pop_2020"), "datasets": DEC}])
add("How many residents does Essex County have?", L, gold=acs("Essex County", "total_pop"), ds=ACS, how="ACS county total_pop",
    alt=[{"gold": dec_val("Essex County", "pop_2020"), "datasets": DEC}])
add("What's the median household income in Bloomfield?", L, gold=acs("Bloomfield", "median_household_income"), ds=ACS, how="ACS B19013")
add("Median household income for Irvington?", L, gold=acs("Irvington", "median_household_income"), ds=ACS, how="ACS B19013")
add("What is the typical household income in West Orange?", L, gold=acs("West Orange", "median_household_income"), ds=ACS, how="ACS B19013")
add("What is the median household income of Essex County as a whole?", L, gold=acs("Essex County", "median_household_income"), ds=ACS, how="ACS B19013 county")
add("What is the poverty rate in Newark?", L, gold=acs("Newark", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="B17001_002 / B17001_001")
add("What percent of East Orange residents live below the poverty line?", L, gold=acs("East Orange", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="poverty rate")
add("What's the poverty rate across Essex County?", L, gold=acs("Essex County", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="poverty rate county")
add("How many people in Irvington are below the poverty level?", L, gold=acs("Irvington", "below_poverty"), ds=ACS, how="B17001_002 count")
add("What share of Nutley's population is 65 or older?", L, gold=acs("Nutley", "pop_65_plus", "total_pop"), ds=ACS, tol=0.002, how="65+ / total")
add("How many seniors live in Verona?", L, gold=acs("Verona", "pop_65_plus"), ds=ACS, how="B01001 65+ cells summed")
add("How many residents of Newark are aged 65 and over?", L, gold=acs("Newark", "pop_65_plus"), ds=ACS, how="65+ count")
add("What is the median age in Cedar Grove?", L, gold=acs("Cedar Grove", "median_age"), ds=ACS, how="B01002")
add("Median age of people in Belleville?", L, gold=acs("Belleville", "median_age"), ds=ACS, how="B01002")
add("How many children under 18 live in Bloomfield?", L, gold=acs("Bloomfield", "pop_under_18"), ds=ACS, how="under-18 cells summed")
add("What percentage of Irvington's residents are kids under 18?", L, gold=acs("Irvington", "pop_under_18", "total_pop"), ds=ACS, tol=0.002, how="under 18 / total")
add("What share of households in Newark don't have a car?", L, gold=acs("Newark", "households_no_vehicle", "households"), ds=ACS, tol=0.002, how="B08201_002 / B08201_001")
add("How many households in East Orange have no vehicle?", L, gold=acs("East Orange", "households_no_vehicle"), ds=ACS, how="B08201_002")
add("What percent of workers in South Orange commute by public transit?", L, gold=acs("South Orange Village", "transit_commuters", "workers_16_plus"), ds=ACS, tol=0.002, how="B08301_010 / B08301_001")
add("What share of Maplewood workers take public transit to work?", L, gold=acs("Maplewood", "transit_commuters", "workers_16_plus"), ds=ACS, tol=0.002, how="transit share")
add("What percent of adults in Montclair have a bachelor's degree or higher?", L, gold=acs("Montclair", "bachelors_or_higher", "pop_25_plus"), ds=ACS, tol=0.002, how="B15003_022..025 / B15003_001")
add("Share of Newark adults with a college degree?", L, gold=acs("Newark", "bachelors_or_higher", "pop_25_plus"), ds=ACS, tol=0.002, how="bachelor's+ share")
add("What percentage of Belleville residents were born abroad?", L, gold=acs("Belleville", "foreign_born", "total_pop"), ds=ACS, tol=0.002, how="B05002_013 / total")
add("How many foreign-born residents live in Newark?", L, gold=acs("Newark", "foreign_born"), ds=ACS, how="B05002_013")
add("What percent of Belleville is Hispanic or Latino?", L, gold=acs("Belleville", "hispanic_or_latino", "total_pop"), ds=ACS, tol=0.002, how="B03003_003 / total")
add("What share of East Orange residents are Black?", L, gold=acs("East Orange", "black_alone", "total_pop"), ds=ACS, tol=0.002, how="B02001_003 / total")
add("What percent of Livingston's population is Asian?", L, gold=acs("Livingston", "asian_alone", "total_pop"), ds=ACS, tol=0.002, how="B02001_005 / total")
add("What's the unemployment rate in Irvington?", L, gold=acs("Irvington", "unemployed", "civilian_labor_force"), ds=ACS, tol=0.002, how="B23025_005 / B23025_003")
add("Unemployment rate in Essex County?", L, gold=acs("Essex County", "unemployed", "civilian_labor_force"), ds=ACS, tol=0.002, how="unemployment county")
add("What is the median rent in Bloomfield?", L, gold=acs("Bloomfield", "median_gross_rent"), ds=ACS, how="B25064")
add("How much is median gross rent in Newark?", L, gold=acs("Newark", "median_gross_rent"), ds=ACS, how="B25064")
add("What is the median home value in Nutley?", L, gold=acs("Nutley", "median_home_value"), ds=ACS, how="B25077")
add("What share of occupied homes in Newark are rented?", L, gold=acs("Newark", "renter_occupied", "occupied_units"), ds=ACS, tol=0.002, how="B25003_003 / B25003_001")
add("How many housing units are in West Caldwell according to the ACS?", L, gold=acs("West Caldwell", "housing_units"), ds=ACS, how="B25001")
add("What is the per capita income in Roseland?", L, gold=acs("Roseland", "per_capita_income"), ds=ACS, how="B19301")
add("What is the population density of East Orange?", L, gold=density("East Orange"), ds=ACS + ["municipal_boundaries"], tol=0.01, how="ACS total_pop / Gazetteer land sq mi")
add("What was Newark's population in the 2020 census?", L, gold=dec_val("Newark", "pop_2020"), ds=DEC, how="2020 PL / TIGERweb POP100")
add("What was the 2010 census population of Caldwell?", L, gold=dec_val("Caldwell", "pop_2010"), ds=DEC, how="2010 SF1 POP100")
add("By what percent did Irvington's population change between 2010 and 2020?", L, gold=dec_val("Irvington", "pct_change_2010_2020"), ds=DEC, tol=0.002, how="(2020-2010)/2010")
add("How much did Montclair grow from 2010 to 2020, in people?", L, gold=dec_val("Montclair", "pop_change_2010_2020"), ds=DEC, how="2020 - 2010")
add("How many housing units did the 2020 census count in Essex Fells?", L, gold=dec_val("Essex Fells", "housing_units_2020"), ds=DEC, how="2020 HU100")
add("What was the percent population change for Essex County from 2010 to 2020?", L, gold=dec_val("Essex County", "pct_change_2010_2020"), ds=DEC, tol=0.002, how="county sum of munis")

# ===================== SPATIAL (40) =====================
S = "spatial"
ST = ["census_blocks_2020", "nj_transit_stops"]
ST65 = ST + ["acs_tracts"]
for name, sn, r, rtxt in [("Newark Penn Station", "NEWARK PENN STATION", 0.5, "half a mile"),
                          ("Newark Broad Street station", "NEWARK BROAD ST", 0.5, "half a mile"),
                          ("the South Orange train station", "SOUTH ORANGE", 1.0, "1 mile"),
                          ("Montclair Heights station", "MONTCLAIR HEIGHTS", 0.25, "a quarter mile"),
                          ("Bloomfield station", "BLOOMFIELD", 0.5, "0.5 miles"),
                          ("the Maplewood train station", "MAPLEWOOD", 0.5, "half a mile"),
                          ("Short Hills station", "SHORT HILLS", 1.0, "one mile"),
                          ("Brick Church station", "BRICK CHURCH", 0.25, "a quarter mile")]:
    add(f"How many people live within {rtxt} of {name}?", S, gold=near(*station(sn), r), ds=ST, tol=0.01,
        how=f"sum 2020 block POP100 with interior point within {r} mi of GTFS stop {sn}")
for name, sn, r, rtxt in [("Newark Penn Station", "NEWARK PENN STATION", 0.5, "half a mile"),
                          ("Upper Montclair station", "UPPER MONTCLAIR", 0.5, "half a mile"),
                          ("the East Orange station", "EAST ORANGE", 0.5, "0.5 mi"),
                          ("Millburn station", "MILLBURN", 1.0, "a mile"),
                          ("the Orange train station", "ORANGE", 0.25, "a quarter mile")]:
    add(f"How many seniors (65+) live within {rtxt} of {name}?", S, gold=near(*station(sn), r, "seniors"), ds=ST65,
        tol=0.02, how=f"blocks within {r} mi x tract ACS 65+ share")
add("How many children live within half a mile of the Watsessing Avenue station?", S,
    gold=near(*station("WATSESSING AVENUE"), 0.5, "children"), ds=ST65, tol=0.02, how="blocks x tract under-18 share")
add("How many people live within 1000 feet of the Military Park light rail station?", S,
    gold=near(*station("MILITARY PARK LIGHT RAIL STATION"), 1000 / 5280), ds=ST, tol=0.02, how="0.1894 mi radius")
add("Population within 0.5 miles of the Branch Brook Park light rail stop?", S,
    gold=near(*station("BRANCH BROOK PARK LIGHT RAIL STATION"), 0.5), ds=ST, tol=0.01, how="blocks within 0.5 mi")
add("How many people live within one mile of the center of Livingston?", S, gold=near(*center("Livingston"), 1.0),
    ds=["census_blocks_2020", "municipal_boundaries"], tol=0.01, how="Gazetteer internal point, 1 mi")
add("How many residents live within 2 miles of the center of Newark?", S, gold=near(*center("Newark"), 2.0),
    ds=["census_blocks_2020", "municipal_boundaries"], tol=0.01, how="Gazetteer internal point, 2 mi")
add("How many people live within half a mile of 40.7357, -74.1724?", S, gold=near(40.7357, -74.1724, 0.5),
    ds=["census_blocks_2020"], tol=0.01, how="point radius")
add("How many people live within 1 mile of the point 40.8259, -74.2090?", S, gold=near(40.8259, -74.2090, 1.0),
    ds=["census_blocks_2020"], tol=0.01, how="point radius")
add("How many bus stops are there in Montclair?", S, gold=stop_count("Montclair", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique GTFS bus stop_ids in Montclair")
add("How many NJ Transit bus stops does Newark have?", S, gold=stop_count("Newark", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique bus stop_ids")
add("Number of bus stops in Nutley?", S, gold=stop_count("Nutley", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique bus stop_ids")
add("How many bus stops are in Essex County?", S, gold=stop_count("Essex County", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique bus stop_ids county")
add("How many train stations are in Montclair?", S, gold=stop_count("Montclair", ["rail"], True), ds=["nj_transit_stops"], tol=0, how="unique rail station names")
add("How many NJ Transit rail stations are there in Essex County?", S, gold=stop_count("Essex County", ["rail"], True), ds=["nj_transit_stops"], tol=0, how="unique rail station names")
add("How many Newark Light Rail stations are in Newark?", S, gold=stop_count("Newark", ["light rail"], True), ds=["nj_transit_stops"], tol=0, how="unique light rail station names")
add("How many commuter rail stations does Bloomfield have?", S, gold=stop_count("Bloomfield", ["rail"], True), ds=["nj_transit_stops"], tol=0, how="rail station names")
add("How many bus stops are in Fairfield?", S, gold=stop_count("Fairfield", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique bus stop_ids")
add("What share of Bloomfield residents live within a quarter mile of a bus stop?", S,
    gold=coverage("Bloomfield", ["bus"], 0.25), ds=ST, tol=0.003, how="blocks in town within 0.25 mi of any bus stop / town pop")
add("What percent of Newark's population lives within half a mile of a train station?", S,
    gold=coverage("Newark", ["rail"], 0.5), ds=ST, tol=0.003, how="0.5 mi of rail stations")
add("What percentage of Livingston residents are within a quarter mile of any bus stop?", S,
    gold=coverage("Livingston", ["bus"], 0.25), ds=ST, tol=0.003, how="0.25 mi bus")
add("What share of Essex County residents live within a quarter mile of a bus stop?", S,
    gold=coverage("Essex County", ["bus"], 0.25), ds=ST, tol=0.003, how="county 0.25 mi bus")
add("What percent of Montclair residents live within half a mile of a rail station?", S,
    gold=coverage("Montclair", ["rail"], 0.5), ds=ST, tol=0.003, how="0.5 mi rail")
add("What share of seniors in East Orange live within a quarter mile of a bus stop?", S,
    gold=coverage("East Orange", ["bus"], 0.25, "seniors"), ds=ST65, tol=0.005, how="65+ estimate within 0.25 mi of bus")
add("What percent of Maplewood's population is within 1 mile of a train station?", S,
    gold=coverage("Maplewood", ["rail"], 1.0), ds=ST, tol=0.003, how="1 mi rail")
add("What share of Newark residents live within half a mile of a light rail station?", S,
    gold=coverage("Newark", ["light rail"], 0.5), ds=ST, tol=0.003, how="0.5 mi light rail")
add("What percent of West Orange residents live within 0.25 miles of a bus stop?", S,
    gold=coverage("West Orange", ["bus"], 0.25), ds=ST, tol=0.003, how="0.25 mi bus")
add("How many seniors live within a quarter mile of the Bay Street station?", S,
    gold=near(*station("BAY STREET"), 0.25, "seniors"), ds=ST65, tol=0.02, how="blocks x tract 65+ share")
add("How many people live within a 10 minute walk (half a mile) of Mountain Station?", S,
    gold=near(*station("MOUNTAIN STATION"), 0.5), ds=ST, tol=0.01, how="0.5 mi")
add("Population living within 1.5 miles of Newark Airport station?", S,
    gold=near(*station("NEWARK AIRPORT RAILROAD STATION"), 1.5), ds=ST, tol=0.01, how="1.5 mi, Essex and Union blocks")
add("How many people live within 0.75 miles of the Glen Ridge train station?", S,
    gold=near(*station("GLEN RIDGE"), 0.75), ds=ST, tol=0.01, how="0.75 mi")
add("How many people live within 0.3 miles of Walnut Street station in Montclair?", S,
    gold=near(*station("WALNUT STREET"), 0.3), ds=ST, tol=0.01, how="0.3 mi")

# ===================== COMPARISON (35) =====================
C = "comparison"
add("Which Essex County town grew fastest between 2010 and 2020?", C, gold=rank("pct_change_2010_2020", src="dec", county="Essex")[0], atype="entity", ds=DEC, how="max pct change")
add("Which three municipalities had the fastest population growth from 2010 to 2020?", C, gold=rank("pct_change_2010_2020", src="dec", n=3), atype="entities", ds=DEC, how="top 3 pct change")
add("Which town added the most people between 2010 and 2020?", C, gold=rank("pop_change_2010_2020", src="dec")[0], atype="entity", ds=DEC, how="max absolute change")
add("Which Essex municipality grew the slowest from 2010 to 2020?", C, gold=rank("pct_change_2010_2020", src="dec", order="lowest", county="Essex")[0], atype="entity", ds=DEC, how="min pct change")
add("Which town in Essex County has the highest poverty rate?", C, gold=rank("below_poverty", "poverty_universe", county="Essex")[0], atype="entity", ds=ACS, how="max poverty rate")
add("Which Essex town has the lowest poverty rate?", C, gold=rank("below_poverty", "poverty_universe", order="lowest", county="Essex")[0], atype="entity", ds=ACS, how="min poverty rate")
add("What are the top 3 towns by share of households without a car?", C, gold=rank("households_no_vehicle", "households", n=3), atype="entities", ds=ACS, how="top 3 no-vehicle share")
add("Which municipality has the oldest population (highest median age)?", C, gold=rank("median_age")[0], atype="entity", ds=ACS, how="max median age")
add("Which town has the youngest median age?", C, gold=rank("median_age", order="lowest")[0], atype="entity", ds=ACS, how="min median age")
add("Which Essex County municipality has the largest population?", C, gold=rank("total_pop", county="Essex")[0], atype="entity", ds=ACS, how="max total_pop")
add("What is the smallest town in Essex County by population?", C, gold=rank("total_pop", order="lowest", county="Essex")[0], atype="entity", ds=ACS, how="min total_pop")
add("Which town has the highest share of residents aged 65 and over?", C, gold=rank("pop_65_plus", "total_pop")[0], atype="entity", ds=ACS, how="max 65+ share")
add("Which town has the highest percentage of workers commuting by public transit?", C, gold=rank("transit_commuters", "workers_16_plus")[0], atype="entity", ds=ACS, how="max transit share")
add("Which Essex town has the lowest median household income?", C, gold=rank("median_household_income", order="lowest", county="Essex")[0], atype="entity", ds=ACS, how="min B19013")
add("Which town has the highest median rent?", C, gold=rank("median_gross_rent")[0], atype="entity", ds=ACS, how="max B25064")
add("Which municipality has the highest median home value?", C, gold=rank("median_home_value")[0], atype="entity", ds=ACS, how="max B25077")
add("Which town has the highest unemployment rate?", C, gold=rank("unemployed", "civilian_labor_force")[0], atype="entity", ds=ACS, how="max unemployment rate")
add("Which Essex town has the largest share of foreign-born residents?", C, gold=rank("foreign_born", "total_pop", county="Essex")[0], atype="entity", ds=ACS, how="max foreign-born share")
add("Which town has the highest share of renters?", C, gold=rank("renter_occupied", "occupied_units")[0], atype="entity", ds=ACS, how="max renter share")
add("List the 5 Essex towns with the highest share of adults holding a bachelor's degree.", C, gold=rank("bachelors_or_higher", "pop_25_plus", n=5, county="Essex"), atype="entities", ds=ACS, how="top 5 bachelor's share")
add("Which town is the most densely populated?", C, gold=rank("density")[0], atype="entity", ds=ACS + ["municipal_boundaries"], how="max pop / land area")
add("Which has a higher median household income, Montclair or West Orange?", C, gold=compare(["Montclair", "West Orange"], "median_household_income"), atype="entity", ds=ACS, how="compare B19013")
add("Compare the poverty rates of Irvington and East Orange: which is higher?", C, gold=compare(["Irvington", "East Orange"], "below_poverty", "poverty_universe"), atype="entity", ds=ACS, how="compare poverty rate")
add("Is Verona or Cedar Grove older, by median age?", C, gold=compare(["Verona", "Cedar Grove"], "median_age"), atype="entity", ds=ACS, how="compare median age")
add("Which grew faster from 2010 to 2020, Newark or East Orange?", C, gold=compare(["Newark", "East Orange"], "pct_change_2010_2020", src="dec"), atype="entity", ds=DEC, how="compare pct change")
add("Does Bloomfield or Belleville have more residents?", C, gold=compare(["Bloomfield", "Belleville"], "total_pop"), atype="entity", ds=ACS, how="compare total_pop")
add("Which has a larger share of households without a vehicle: Newark or Irvington?", C, gold=compare(["Newark", "Irvington"], "households_no_vehicle", "households"), atype="entity", ds=ACS, how="compare no-vehicle share")
add("Is the unemployment rate higher in Newark or in Essex County overall?", C, gold=compare(["Newark", "Essex County"], "unemployed", "civilian_labor_force"), atype="entity", ds=ACS, how="compare unemployment rate")
add("Which has more seniors as a share of population, Livingston or Millburn?", C, gold=compare(["Livingston", "Millburn"], "pop_65_plus", "total_pop"), atype="entity", ds=ACS, how="compare 65+ share")
add("Between Maplewood and South Orange, which has a higher share of transit commuters?", C, gold=compare(["Maplewood", "South Orange Village"], "transit_commuters", "workers_16_plus"), atype="entity", ds=ACS, how="compare transit share")
add("How many census tracts in Essex County have a poverty rate above 30%?", C, gold=tracts("below_poverty", ">", 30, "poverty_universe", county="Essex"), ds=["acs_tracts"], tol=0, how="count tracts with poverty rate > 30")
add("How many census tracts have a median household income below $50,000?", C, gold=tracts("median_household_income", "<", 50000), ds=["acs_tracts"], tol=0, how="count tracts B19013 < 50000")
add("How many tracts in Essex have more than 40% of households without a car?", C, gold=tracts("households_no_vehicle", ">", 40, "households", county="Essex"), ds=["acs_tracts"], tol=0, how="count tracts no-vehicle share > 40")
add("How many census tracts have over 20% of residents aged 65 or older?", C, gold=tracts("pop_65_plus", ">", 20, "total_pop"), ds=["acs_tracts"], tol=0, how="count tracts 65+ share > 20")
add("How many census tracts in Essex County have a median household income above $150,000?", C, gold=tracts("median_household_income", ">", 150000, county="Essex"), ds=["acs_tracts"], tol=0, how="count tracts B19013 > 150000")

# ===================== NEEDS CLARIFICATION (15) =====================
K = "needs_clarification"
for q in ["How many seniors live near the train station?",
          "How many people live near the station?",
          "What is the population of Orange?",
          "What's the median income in Orange?",
          "How many people live within walking distance of Newark Penn Station?",
          "How many people live near Bloomfield station?",
          "How many people live close to downtown?",
          "How many seniors live near me?",
          "What's the poverty rate?",
          "What is the median household income?",
          "How many kids live around the park?",
          "How many people are near the bus stop?",
          "How many residents live close to the South Orange station?",
          "Is Orange growing?",
          "What share of people live near transit?"]:
    add(q, K, behavior="clarify", how="vague: unnamed place/station, no distance, or ambiguous 'Orange'")

# ===================== OUT OF SCOPE (15) =====================
O = "out_of_scope"
# These three were out of scope when only Essex was covered; they keep their ids (q139-q141).
add("What is the population of Jersey City?", L, gold=acs("Jersey City", "total_pop"), ds=ACS, how="ACS total_pop (Hudson)",
    alt=[{"gold": dec_val("Jersey City", "pop_2020"), "datasets": DEC}])
add("What is the median household income in Hoboken?", L, gold=acs("Hoboken", "median_household_income"), ds=ACS, how="ACS B19013 (Hudson)")
add("How many people live within half a mile of New Brunswick station?", S, gold=near(*station("NEW BRUNSWICK"), 0.5),
    ds=ST, tol=0.01, how="blocks within 0.5 mi of GTFS stop NEW BRUNSWICK (Middlesex)")
for q, why in [("Which town in Bergen County grew fastest?", "outside the four counties"),
               ("What is the violent crime rate in Newark?", "crime data not loaded"),
               ("Which Essex County town is the safest?", "crime/opinion"),
               ("What are the average SAT scores at Montclair High School?", "school data not loaded"),
               ("What is the graduation rate in East Orange schools?", "school data not loaded"),
               ("What is the property tax rate in Livingston?", "tax data not loaded"),
               ("How big is Newark's municipal budget?", "budget data not loaded"),
               ("What will Newark's population be in 2040?", "prediction"),
               ("Which Essex town is the best place to raise a family?", "opinion"),
               ("How many COVID cases were there in Irvington?", "health data not loaded"),
               ("How many riders use Newark Broad Street station each day?", "ridership not loaded"),
               ("When is the next train from South Orange?", "real-time not loaded")]:
    add(q, O, behavior="refuse", how=why)


# ===================== HUDSON, MIDDLESEX, UNION (added with the scope expansion) =====================
HU, MI, UN = "Hudson", "Middlesex", "Union"
# -- Hudson
add("How many people live in Bayonne?", L, gold=acs("Bayonne", "total_pop"), ds=ACS, how="ACS total_pop",
    alt=[{"gold": dec_val("Bayonne", "pop_2020"), "datasets": DEC}])
add("What is the poverty rate in Union City?", L, gold=acs("Union City", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="poverty rate")
add("What share of West New York residents were born abroad?", L, gold=acs("West New York", "foreign_born", "total_pop"), ds=ACS, tol=0.002, how="foreign-born share")
add("What is the median gross rent in Hoboken?", L, gold=acs("Hoboken", "median_gross_rent"), ds=ACS, how="B25064")
add("What was Hudson County's population in the 2020 census?", L, gold=dec_val("Hudson County", "pop_2020"), ds=DEC, how="sum of 2020 POP100 over Hudson towns")
add("How many people live within half a mile of the Journal Square PATH station?", S,
    gold=near(*station("Journal Square", "path"), 0.5), ds=ST, tol=0.01, how="blocks within 0.5 mi of PATH Journal Square")
add("How many people live within a quarter mile of Hoboken Terminal?", S, gold=near(*station("HOBOKEN"), 0.25), ds=ST, tol=0.01,
    how="blocks within 0.25 mi of NJ Transit HOBOKEN")
add("How many PATH stations are in Jersey City?", S, gold=float(stops[(stops["mode"] == "path") & (stops["municipality"] == "Jersey City")]["stop_name"].nunique()),
    ds=["nj_transit_stops"], tol=0, how="unique PATH station names in Jersey City")
add("How many light rail stations does Bayonne have?", S, gold=stop_count("Bayonne", ["light rail"], True), ds=["nj_transit_stops"], tol=0, how="HBLR station names in Bayonne")
add("What share of Hoboken residents live within a quarter mile of a bus stop?", S, gold=coverage("Hoboken", ["bus"], 0.25), ds=ST, tol=0.003, how="0.25 mi bus")
add("Which town in Hudson County has the highest poverty rate?", C, gold=rank("below_poverty", "poverty_universe", county=HU)[0], atype="entity", ds=ACS, how="max poverty rate, Hudson")
add("Which has a higher median household income, Hoboken or Jersey City?", C, gold=compare(["Hoboken", "Jersey City"], "median_household_income"), atype="entity", ds=ACS, how="compare B19013")
add("Which Hudson County town is the most densely populated?", C, gold=rank("density", county=HU)[0], atype="entity", ds=ACS + ["municipal_boundaries"], how="max pop / land area, Hudson")
add("How many census tracts in Hudson County have a poverty rate above 25%?", C, gold=tracts("below_poverty", ">", 25, "poverty_universe", county=HU), ds=["acs_tracts"], tol=0, how="count Hudson tracts poverty > 25")
# -- Middlesex
add("What is the population of Edison?", L, gold=acs("Edison", "total_pop"), ds=ACS, how="ACS total_pop",
    alt=[{"gold": dec_val("Edison", "pop_2020"), "datasets": DEC}])
add("What is the median household income in Plainsboro?", L, gold=acs("Plainsboro", "median_household_income"), ds=ACS, how="B19013")
add("What is the poverty rate in New Brunswick?", L, gold=acs("New Brunswick", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="poverty rate")
add("What percent of Edison's population is Asian?", L, gold=acs("Edison", "asian_alone", "total_pop"), ds=ACS, tol=0.002, how="B02001_005 / total")
add("By what percent did Middlesex County's population change between 2010 and 2020?", L, gold=dec_val("Middlesex County", "pct_change_2010_2020"), ds=DEC, tol=0.002, how="county sum of towns")
add("How many people live within 1 mile of Metropark station?", S, gold=near(*station("METROPARK"), 1.0), ds=ST, tol=0.01, how="1 mi")
add("How many seniors live within half a mile of the Metuchen train station?", S, gold=near(*station("METUCHEN"), 0.5, "seniors"), ds=ST65, tol=0.02, how="blocks x tract 65+ share")
add("How many bus stops are in Woodbridge?", S, gold=stop_count("Woodbridge", ["bus"]), ds=["nj_transit_stops"], tol=0, how="unique bus stop_ids")
add("What percent of Perth Amboy residents live within a quarter mile of a bus stop?", S, gold=coverage("Perth Amboy", ["bus"], 0.25), ds=ST, tol=0.003, how="0.25 mi bus")
add("Which three Middlesex towns grew fastest between 2010 and 2020?", C, gold=rank("pct_change_2010_2020", src="dec", n=3, county=MI), atype="entities", ds=DEC, how="top 3 pct change, Middlesex")
add("Which Middlesex County town has the highest median household income?", C, gold=rank("median_household_income", county=MI)[0], atype="entity", ds=ACS, how="max B19013, Middlesex")
add("Is the poverty rate higher in Perth Amboy or in Middlesex County overall?", C, gold=compare(["Perth Amboy", "Middlesex County"], "below_poverty", "poverty_universe"), atype="entity", ds=ACS, how="compare poverty rate")
# -- Union
add("What is the population of Elizabeth?", L, gold=acs("Elizabeth", "total_pop"), ds=ACS, how="ACS total_pop",
    alt=[{"gold": dec_val("Elizabeth", "pop_2020"), "datasets": DEC}])
add("What is the median household income in Westfield?", L, gold=acs("Westfield", "median_household_income"), ds=ACS, how="B19013")
add("What is the poverty rate in Plainfield?", L, gold=acs("Plainfield", "below_poverty", "poverty_universe"), ds=ACS, tol=0.002, how="poverty rate")
add("What's the unemployment rate in Union County?", L, gold=acs("Union County", "unemployed", "civilian_labor_force"), ds=ACS, tol=0.002, how="unemployment county")
add("What was the 2010 census population of Union Township?", L, gold=dec_val("Union Township", "pop_2010"), ds=DEC, how="2010 POP100")
add("How many people live within half a mile of Elizabeth station?", S, gold=near(*station("ELIZABETH"), 0.5), ds=ST, tol=0.01, how="0.5 mi")
add("How many NJ Transit rail stations are in Union County?", S, gold=stop_count("Union County", ["rail"], True), ds=["nj_transit_stops"], tol=0, how="unique rail station names, Union")
add("What share of Elizabeth residents live within a quarter mile of a bus stop?", S, gold=coverage("Elizabeth", ["bus"], 0.25), ds=ST, tol=0.003, how="0.25 mi bus")
add("Which town in Union County has the highest median household income?", C, gold=rank("median_household_income", county=UN)[0], atype="entity", ds=ACS, how="max B19013, Union")
add("Does Summit or Westfield have a higher share of adults with a bachelor's degree?", C, gold=compare(["Summit", "Westfield"], "bachelors_or_higher", "pop_25_plus"), atype="entity", ds=ACS, how="compare bachelor's share")
add("Which grew faster from 2010 to 2020, Rahway or Linden?", C, gold=compare(["Rahway", "Linden"], "pct_change_2010_2020", src="dec"), atype="entity", ds=DEC, how="compare pct change")
add("Which has a higher poverty rate, Hudson County or Union County?", C, gold=compare(["Hudson County", "Union County"], "below_poverty", "poverty_universe"), atype="entity", ds=ACS, how="compare county poverty rates")
# -- clarify and refuse in the new scope
for q in ["What is the population of the county?",
          "How many people live near Hoboken Terminal?",
          "How many seniors live near the PATH station?"]:
    add(q, K, behavior="clarify", how="vague: which county / no distance / unnamed station")
for q, why in [("What is the population of Paterson?", "Passaic County, outside the four counties"),
               ("What is the median household income in Hackensack?", "Bergen County, outside the four counties"),
               ("How many people live within half a mile of Morristown station?", "Morris County, outside the four counties"),
               ("What is the violent crime rate in Jersey City?", "crime data not loaded"),
               ("How good are the schools in Edison?", "school data not loaded")]:
    add(q, O, behavior="refuse", how=why)


# -- walkability (EPA National Walkability Index, population-weighted over 2020 blocks) --------------
WALK_T = ["acs_municipalities", "census_blocks_2020", "epa_walkability", "nj_transit_stops"]   # town / county
WALK_S = ["census_blocks_2020", "epa_walkability", "nj_transit_stops"]                          # around a station
WALK_R = ["census_blocks_2020", "epa_walkability"]                                              # rank / compare


def walk_place(place):
    b = blk[blk["county"] == COUNTY_NAMES[place]] if place in COUNTY_NAMES else blk[blk["municipality"] == place]
    return float((b["walk"] * b["pop"]).sum() / b["pop"].sum())


def walk_near(lat, lon, r):
    d = dist_mi(lat, lon, blk["lat"].to_numpy(), blk["lon"].to_numpy())
    b = blk[(d <= r) & (blk["pop"] > 0)]
    return float((b["walk"] * b["pop"]).sum() / b["pop"].sum())


def walk_series(county=None):
    b = blk.dropna(subset=["municipality"])
    w = (b["walk"] * b["pop"]).groupby(b["municipality"]).sum() / b["pop"].groupby(b["municipality"]).sum()
    if county:
        w = w[w.index.isin(acs_m.loc[acs_m["county"] == county, "municipality"])]
    return w


def walk_rank(order="highest", n=1, county=None):
    return list(walk_series(county).sort_values(ascending=(order == "lowest")).index[:n])


def walk_compare(places):
    return max(places, key=walk_place)


ES = "Essex"
add("How walkable is Hoboken?", S, gold=walk_place("Hoboken"), ds=WALK_T, tol=0.01, how="pop-weighted EPA walk index")
add("Is Edison a good place to live without a car?", S, gold=walk_place("Edison"), ds=WALK_T, tol=0.01,
    how="walkability of Edison (index; tool also reports no-vehicle share and transit access)")
add("How easy is it to get around Montclair on foot?", S, gold=walk_place("Montclair"), ds=WALK_T, tol=0.01, how="walk index")
add("How pedestrian-friendly is New Brunswick?", S, gold=walk_place("New Brunswick"), ds=WALK_T, tol=0.01, how="walk index")
add("What is the walkability score of Union County?", S, gold=walk_place("Union County"), ds=WALK_T, tol=0.01,
    how="county walk index")
add("How walkable is the area within half a mile of Metuchen station?", S, gold=walk_near(*station("METUCHEN"), 0.5),
    ds=WALK_S, tol=0.01, how="walk index of blocks within 0.5 mi")
add("How walkable is the neighborhood around Summit station?", S, gold=walk_near(*station("SUMMIT"), 0.5),
    ds=WALK_S, tol=0.01, how="default 0.5 mi around the station")
add("Which town in the four counties is the most walkable?", C, gold=walk_rank()[0], atype="entity", ds=WALK_R,
    how="max walk index of 80 towns")
add("What are the three least walkable towns in Middlesex County?", C, gold=walk_rank("lowest", 3, MI),
    atype="entities", ds=WALK_R, how="bottom 3 walk index, Middlesex")
add("Which Union County town is most walkable?", C, gold=walk_rank(county=UN)[0], atype="entity", ds=WALK_R,
    how="max walk index, Union")
add("Which Essex County town is the least walkable for people without a car?", C, gold=walk_rank("lowest", county=ES)[0],
    atype="entity", ds=WALK_R, how="min walk index, Essex")
add("Is Westfield or Cranford more walkable?", C, gold=walk_compare(["Westfield", "Cranford"]), atype="entity",
    ds=WALK_R, how="compare walk index")
add("Which is more walkable, Hudson County or Middlesex County?", C,
    gold=walk_compare(["Hudson County", "Middlesex County"]), atype="entity", ds=WALK_R, how="compare county walk index")
add("How walkable is my neighborhood?", K, behavior="clarify", how="no place given")
add("How walkable is the area around the train station?", K, behavior="clarify", how="unnamed station")
add("How walkable is Morristown?", O, behavior="refuse", how="Morris County, outside the four counties")


# -- Middlesex County open GIS data: RIDE shuttle and community facilities -----------------------------
ride = pd.read_csv(DATA / "ride_shuttle_stops.csv")
ride_lines = json.loads((DATA / "ride_shuttle_routes.geojson").read_text())["features"]
fac = pd.read_csv(DATA / "middlesex_facilities.csv")
RIDE_DS = ["ride_shuttle"]
FAC_DS = ["middlesex_facilities"]


def _densify(routes, step_mi=0.005):
    """Points every ~25 ft along the route lines (a different method from the tool's point-to-segment math)."""
    pts = []
    for f in ride_lines:
        if f["properties"]["route"] not in routes:
            continue
        c = f["geometry"]["coordinates"]
        for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
            n = max(1, int(math.ceil(float(dist_mi(y0, x0, y1, x1)) / step_mi)))
            for t in np.linspace(0, 1, n + 1):
                pts.append((y0 + t * (y1 - y0), x0 + t * (x1 - x0)))
    return np.array(pts)


def near_route(routes, r, group="all", place=None, pct=False):
    b = blk if place is None else blk[blk["municipality"] == place]
    pts = _densify(routes)
    sub = b[(b["lat"].between(pts[:, 0].min() - 0.05, pts[:, 0].max() + 0.05))
            & (b["lon"].between(pts[:, 1].min() - 0.07, pts[:, 1].max() + 0.07))]
    dmin = np.array([dist_mi(la, lo, pts[:, 0], pts[:, 1]).min() for la, lo in zip(sub["lat"], sub["lon"])])
    w = GROUPCOL[group]
    val = float(w.loc[sub.index[dmin <= r]].sum())
    return 100 * val / float(w.loc[b.index].sum()) if pct else val


def near_any(pts_lat, pts_lon, r, group="all", place=None, pct=False):
    b = blk if place is None else blk[blk["municipality"] == place]
    hit = np.array([(dist_mi(la, lo, pts_lat, pts_lon) <= r).any() for la, lo in zip(b["lat"], b["lon"])])
    w = GROUPCOL[group]
    val = float(w.loc[b.index[hit]].sum())
    return 100 * val / float(w.loc[b.index].sum()) if pct else val


def kind(k):
    return fac[fac["kind"] == k]


nb_la, nb_lo = station("NEW BRUNSWICK")
me_la, me_lo = station("METUCHEN")
sm = kind("supermarket")
add("How many RIDE shuttle stops are in Sayreville?", S, gold=int((ride["municipality"] == "Sayreville").sum()),
    ds=RIDE_DS, how="RIDE stops whose point falls in Sayreville")
add("Does the RIDE shuttle stop in South River?", S, gold=int((ride["municipality"] == "South River").sum()),
    ds=RIDE_DS, how="number of RIDE stops in South River (1 = yes)")
add("Does the RIDE shuttle stop in Edison?", S, gold=int((ride["municipality"] == "Edison").sum()), ds=RIDE_DS,
    how="no RIDE stop in Edison (0)")
add("How many stops does the M1 shuttle make?", S, gold=int((ride["route"] == "M1").sum()), ds=RIDE_DS,
    how="stops on RIDE route M1")
add("How many seniors live within 3/4 mile of the M7 shuttle route?", S, gold=near_route(["M7"], 0.75, "seniors"),
    ds=["acs_tracts", "census_blocks_2020", "ride_shuttle"], tol=0.01,
    how="blocks within 0.75 mi of the densified M7 line, 65+ apportioned from tract ACS")
add("How many people live within 0.75 miles of the RIDE shuttle routes?", S, gold=near_route(["M1", "M7"], 0.75),
    ds=["census_blocks_2020", "ride_shuttle"], tol=0.01, how="blocks within 0.75 mi of either route line (detour zone)")
add("What share of Old Bridge residents live within half a mile of the M7 route?", S,
    gold=near_route(["M7"], 0.5, place="Old Bridge", pct=True), ds=["census_blocks_2020", "ride_shuttle"], tol=0.01,
    how="share of Old Bridge 2020 pop in blocks within 0.5 mi of the M7 line")
add("How many people live within a quarter mile of a RIDE shuttle stop?", S,
    gold=near_any(ride["lat"].to_numpy(), ride["lon"].to_numpy(), 0.25), ds=["census_blocks_2020", "ride_shuttle"],
    tol=0.01, how="blocks within 0.25 mi of any of the 18 RIDE stops")
add("How many public libraries are in Edison?", S, gold=int((kind("library")["municipality"] == "Edison").sum()),
    ds=FAC_DS, how="county library layer, points in Edison")
add("How many food pantries are in New Brunswick?", S,
    gold=int((kind("food_pantry")["municipality"] == "New Brunswick").sum()), ds=FAC_DS,
    how="county Accessing Healthy Foods pantry layer, points in New Brunswick")
add("How many food pantries are within half a mile of New Brunswick station?", S,
    gold=int((dist_mi(nb_la, nb_lo, kind("food_pantry")["lat"], kind("food_pantry")["lon"]) <= 0.5).sum()),
    ds=FAC_DS + ["nj_transit_stops"], how="pantries within 0.5 mi of the NJT New Brunswick station")
add("Where is the nearest supermarket to Metuchen station?", S, atype="entity",
    gold=sm.iloc[int(np.argmin(dist_mi(me_la, me_lo, sm["lat"].to_numpy(), sm["lon"].to_numpy())))]["name"],
    ds=FAC_DS + ["nj_transit_stops"], how="supermarket with the smallest distance to Metuchen station")
add("What share of Perth Amboy residents live within half a mile of a supermarket?", S,
    gold=near_any(sm["lat"].to_numpy(), sm["lon"].to_numpy(), 0.5, place="Perth Amboy", pct=True),
    ds=["census_blocks_2020", "middlesex_facilities"], tol=0.01, how="share of Perth Amboy blocks' pop within 0.5 mi of any supermarket")
add("What percent of Woodbridge seniors live within a mile of a senior center?", S,
    gold=near_any(kind("senior_center")["lat"].to_numpy(), kind("senior_center")["lon"].to_numpy(), 1.0, "seniors",
                  place="Woodbridge", pct=True),
    ds=["acs_tracts", "census_blocks_2020", "middlesex_facilities"], tol=0.01,
    how="share of Woodbridge 65+ (modelled) within 1 mi of a senior center")
add("How many senior centers are there in Middlesex County?", S, gold=len(kind("senior_center")), ds=FAC_DS,
    how="rows in the county senior center layer")
add("How many people live near the shuttle?", K, behavior="clarify", how="no distance given")
add("Where is the nearest food pantry to my house?", K, behavior="clarify", how="no location given")
add("How many libraries are in Newark?", O, behavior="refuse", how="county facility layers cover Middlesex only")


def main():
    cats = pd.Series([q["category"] for q in Q]).value_counts().to_dict()
    with OUT.open("w") as fh:
        for q in Q:
            fh.write(json.dumps(q) + "\n")
    print(f"wrote {len(Q)} questions to {OUT}: {cats}")


if __name__ == "__main__":
    main()
