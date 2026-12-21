"""Download and prepare the real public datasets for the covered NJ counties
(Essex, Hudson, Middlesex and Union; see essex_agent.config.COUNTIES).

Run:  python -m essex_agent.data.fetch [--out data/processed] [--only acs,decennial,...]

Every step is independent: a failure in one is logged to fetch_log.txt and
the others still run. A manifest.json records the source URL, vintage, row
count and fetch time of every file written, so answers can cite them.

Sources (all public):
  * US Census Bureau API: ACS 5-year detailed tables, 2010 SF1, 2020 PL 94-171
  * Census TIGERweb REST services: 2020 block internal points + population,
    county subdivision (municipality) boundaries
  * Census Gazetteer files: land area and internal points (fallback)
  * NJ Transit GTFS (bus and rail), via the Mobility Database mirror
  * EPA National Walkability Index (Smart Location Database v3), by block group,
    from EPA's public ArcGIS service
  * Middlesex County Division of GIS (the county's open data portal, ArcGIS Online): RIDE community
    shuttle routes and stops, and community facilities (libraries, food pantries, supermarkets, senior
    centers, county parks and others)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from essex_agent.config import COUNTIES, DATA_DIR, STATE_FIPS
from essex_agent.geo import point_in_geojson_geometry

CENSUS_API = "https://api.census.gov/data"
CENSUS_KEY = os.environ.get("CENSUS_API_KEY", "").strip()
UA = {"User-Agent": "essex-open-data-agent/0.1 (research prototype)"}

# ---------------------------------------------------------------------------
# ACS variables. Each derived variable is a sum of ACS cells; MOEs of sums use
# the Census root-sum-of-squares approximation.
# ---------------------------------------------------------------------------

def _rng(table: str, a: int, b: int) -> list[str]:
    return [f"{table}_{i:03d}" for i in range(a, b + 1)]


ACS_VARS: dict[str, list[str]] = {
    "total_pop": ["B01003_001"],
    "pop_65_plus": _rng("B01001", 20, 25) + _rng("B01001", 44, 49),
    "pop_under_18": _rng("B01001", 3, 6) + _rng("B01001", 27, 30),
    "median_age": ["B01002_001"],
    "median_household_income": ["B19013_001"],
    "per_capita_income": ["B19301_001"],
    "poverty_universe": ["B17001_001"],
    "below_poverty": ["B17001_002"],
    "households": ["B08201_001"],
    "households_no_vehicle": ["B08201_002"],
    "workers_16_plus": ["B08301_001"],
    "transit_commuters": ["B08301_010"],
    "pop_25_plus": ["B15003_001"],
    "bachelors_or_higher": _rng("B15003", 22, 25),
    "foreign_born": ["B05002_013"],
    "hispanic_or_latino": ["B03003_003"],
    "white_alone": ["B02001_002"],
    "black_alone": ["B02001_003"],
    "asian_alone": ["B02001_005"],
    "civilian_labor_force": ["B23025_003"],
    "unemployed": ["B23025_005"],
    "housing_units": ["B25001_001"],
    "occupied_units": ["B25003_001"],
    "owner_occupied": ["B25003_002"],
    "renter_occupied": ["B25003_003"],
    "median_gross_rent": ["B25064_001"],
    "median_home_value": ["B25077_001"],
}
# Medians cannot be summed; their MOE is the published one.
ACS_MEDIANS = {"median_age", "median_household_income", "per_capita_income",
               "median_gross_rent", "median_home_value"}


class FetchLog:
    def __init__(self, out: Path):
        self.out = out
        self.lines: list[str] = []
        self.manifest: dict = {"fetched_at": datetime.now(timezone.utc).isoformat(), "files": {}, "errors": {}}

    def log(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.lines.append(line)

    def record(self, filename: str, **info) -> None:
        self.manifest["files"][filename] = info

    def save(self) -> None:
        old = {}
        mpath = self.out / "manifest.json"
        if mpath.exists():
            try:
                old = json.loads(mpath.read_text()).get("files", {})
            except Exception:
                old = {}
        merged = {**old, **self.manifest["files"]}
        self.manifest["files"] = dict(sorted(merged.items()))
        mpath.write_text(json.dumps(self.manifest, indent=2) + "\n")
        (self.out / "fetch_log.txt").write_text("\n".join(self.lines) + "\n")


def http_get(url: str, params: dict | None = None, timeout: int = 120, retries: int = 4) -> requests.Response:
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:300]}")
        except requests.RequestException as e:  # network hiccup
            last = e
        time.sleep(2 ** attempt)
    raise last  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Census API helpers
# ---------------------------------------------------------------------------

def census_get(dataset: str, get: list[str], geo_for: str, geo_in: list[str]) -> pd.DataFrame:
    """Query the Census API in chunks of <=45 variables and merge on geography."""
    url = f"{CENSUS_API}/{dataset}"
    frames = []
    geo_cols: list[str] = []
    for i in range(0, len(get), 45):
        chunk = get[i:i + 45]
        params = {"get": ",".join(["NAME"] + chunk), "for": geo_for}
        # requests encodes a list as repeated params: in=state:34&in=county:013
        params_list = list(params.items()) + [("in", g) for g in geo_in]
        if CENSUS_KEY:
            params_list.append(("key", CENSUS_KEY))
        r = http_get(url, params=params_list)  # type: ignore[arg-type]
        rows = r.json()
        df = pd.DataFrame(rows[1:], columns=rows[0])
        known = set(chunk) | {"NAME"}
        geo_cols = [c for c in df.columns if c not in known]
        frames.append(df)
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f.drop(columns=["NAME"]), on=geo_cols)
    return out


def _num(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    # Census uses large negative sentinels for "not available"
    return v.where(v > -100000000)


def build_acs_frame(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for name, cells in ACS_VARS.items():
        est = sum(_num(raw[c + "E"]).fillna(0) for c in cells)
        if all(_num(raw[c + "E"]).isna().all() for c in cells):
            est = pd.Series(float("nan"), index=raw.index)
        if len(cells) == 1:
            est = _num(raw[cells[0] + "E"])
            moe = _num(raw[cells[0] + "M"])
        else:
            moe = (sum(_num(raw[c + "M"]).fillna(0) ** 2 for c in cells)) ** 0.5
        out[name] = est
        out[name + "_moe"] = moe
    return out


def short_muni_name(census_name: str) -> str:
    """'Newark city, Essex County, New Jersey' -> 'Newark'."""
    base = census_name.split(",")[0].strip()
    if base.lower().startswith("city of orange"):
        return "City of Orange"
    if base.lower().startswith("south orange village"):
        return "South Orange Village"
    # Names that would clash with a county name once the suffix is stripped.
    if base.lower() == "union township":
        return "Union Township"
    if base.lower() == "middlesex borough":
        return "Middlesex Borough"
    base = re.sub(r"\s+(city|township|town|borough|village|CDP)$", "", base, flags=re.I)
    return base.strip()


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def step_acs(out: Path, log: FetchLog, years: list[int]) -> None:
    cells = sorted({c for cs in ACS_VARS.values() for c in cs})
    get = [c + "E" for c in cells] + [c + "M" for c in cells]
    for year in years:
        try:
            ds = f"{year}/acs/acs5"
            log.log(f"ACS {year}: requesting {len(get)} variables")
            geos = {
                "acs_municipalities.csv": ("county subdivision:*", [f"state:{STATE_FIPS}", f"county:{','.join(COUNTIES)}"]),
                "acs_tracts.csv": ("tract:*", [f"state:{STATE_FIPS}", f"county:{','.join(COUNTIES)}"]),
                "acs_county.csv": (f"county:{','.join(COUNTIES)}", [f"state:{STATE_FIPS}"]),
            }
            for fname, (gfor, gin) in geos.items():
                raw = census_get(ds, get, gfor, gin)
                df = build_acs_frame(raw)
                if "county subdivision" in raw:
                    df.insert(0, "geoid", raw["state"] + raw["county"] + raw["county subdivision"])
                    df.insert(1, "municipality", raw["NAME"].map(short_muni_name))
                    df.insert(2, "census_name", raw["NAME"])
                    df = df[df["total_pop"].fillna(0) > 0]
                elif "tract" in raw:
                    df.insert(0, "geoid", raw["state"] + raw["county"] + raw["tract"])
                    df.insert(1, "census_name", raw["NAME"])
                else:
                    df.insert(0, "geoid", raw["state"] + raw["county"])
                    df.insert(1, "census_name", raw["NAME"])
                df.insert(1, "county", df["geoid"].str[2:5].map(COUNTIES))
                df.insert(len(df.columns), "acs_vintage", f"{year - 4}-{year} ACS 5-year")
                df.to_csv(out / fname, index=False)
                log.record(fname, source=f"{CENSUS_API}/{ds}", vintage=f"{year - 4}-{year} ACS 5-year",
                           rows=len(df), tables=sorted({c.split('_')[0] for c in cells}))
                log.log(f"  wrote {fname}: {len(df)} rows")
            return
        except Exception as e:
            log.log(f"ACS {year} via API failed: {e}")
        try:
            step_acs_summary_file(out, log, year)
            return
        except Exception as e:
            log.log(f"ACS {year} via summary file failed: {e}")
            log.manifest["errors"][f"acs_{year}"] = str(e)
    raise RuntimeError("no ACS vintage succeeded")


ACS_SF = "https://www2.census.gov/programs-surveys/acs/summary_file/{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table}.dat"


def _stream_table(year: int, table: str, prefixes: tuple[str, ...]) -> pd.DataFrame:
    """Stream one ACS table-based summary file and keep only rows for the covered counties."""
    url = ACS_SF.format(year=year, table=table.lower())
    for attempt in range(3):
        try:
            with requests.get(url, headers=UA, stream=True, timeout=300) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                r.encoding = "utf-8"
                lines = r.iter_lines(decode_unicode=True)
                header = next(lines).split("|")
                rows = [ln.split("|") for ln in lines if ln.startswith(prefixes)]
            df = pd.DataFrame(rows, columns=header)
            # B01001_E001 -> B01001_001E (API naming used by build_acs_frame)
            ren = {}
            for c in df.columns:
                m = re.match(r"^([A-Z0-9]+)_([EM])(\d{3})$", c)
                if m:
                    ren[c] = f"{m.group(1)}_{m.group(3)}{m.group(2)}"
            return df.rename(columns=ren)
        except (requests.RequestException, StopIteration) as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: {last}")


def step_acs_summary_file(out: Path, log: FetchLog, year: int) -> None:
    """Fallback when the Census API refuses (it now needs a key): the public ACS
    table-based summary files on www2.census.gov, filtered to the covered counties while streaming."""
    from concurrent.futures import ThreadPoolExecutor

    cells = sorted({c for cs in ACS_VARS.values() for c in cs})
    tables = sorted({c.split("_")[0] for c in cells})
    prefixes = tuple(p for c in COUNTIES for p in (f"0500000US{STATE_FIPS}{c}|", f"0600000US{STATE_FIPS}{c}",
                                                  f"1400000US{STATE_FIPS}{c}"))
    log.log(f"ACS {year}: streaming {len(tables)} summary-file tables")
    with ThreadPoolExecutor(4) as ex:
        frames = list(ex.map(lambda t: _stream_table(year, t, prefixes), tables))
    raw = frames[0]
    for f in frames[1:]:
        raw = raw.merge(f, on="GEO_ID", how="outer")
    raw["geoid"] = raw["GEO_ID"].str.split("US").str[1]
    names: dict[str, str] = {}
    gz = out / "gazetteer_municipalities.csv"
    if gz.exists():
        g = pd.read_csv(gz, dtype={"GEOID": str})
        names = dict(zip(g["GEOID"], g["NAME"]))
    vintage = f"{year - 4}-{year} ACS 5-year"
    src = ACS_SF.format(year=year, table="<table>")
    for fname, sumlev in [("acs_municipalities.csv", "0600000"), ("acs_tracts.csv", "1400000"),
                          ("acs_county.csv", "0500000")]:
        sub = raw[raw["GEO_ID"].str.startswith(sumlev)].reset_index(drop=True)
        df = build_acs_frame(sub)
        df.insert(0, "geoid", sub["geoid"])
        county = sub["geoid"].str[2:5].map(COUNTIES)
        if sumlev == "0600000":
            cn = sub["geoid"].map(names).fillna(sub["geoid"])
            df.insert(1, "municipality", cn.map(short_muni_name))
            df.insert(2, "county", county)
            df.insert(3, "census_name", cn + ", " + county + " County, New Jersey")
            df = df[df["total_pop"].fillna(0) > 0]
        elif sumlev == "1400000":
            tr = sub["geoid"].str[5:]
            label = (tr.astype(int) / 100).map(lambda v: f"{v:g}")
            df.insert(1, "county", county)
            df.insert(2, "census_name", "Census Tract " + label + "; " + county + " County; New Jersey")
        else:
            df.insert(1, "county", county)
            df.insert(2, "census_name", county + " County, New Jersey")
        df["acs_vintage"] = vintage
        df.to_csv(out / fname, index=False)
        log.record(fname, source=src, vintage=vintage, rows=len(df), tables=tables)
        log.log(f"  wrote {fname}: {len(df)} rows")


def step_decennial(out: Path, log: FetchLog) -> None:
    try:
        _step_decennial_api(out, log)
    except Exception as e:
        log.log(f"  decennial via API failed ({e}); using TIGERweb Census2010/Census2020 POP100")
        _step_decennial_tigerweb(out, log)


def _step_decennial_tigerweb(out: Path, log: FetchLog) -> None:
    res = {}
    for yr, service in [(2010, "TIGERweb/tigerWMS_Census2010"), (2020, "TIGERweb/tigerWMS_Census2020")]:
        lid = _arcgis_layer_id(service, r"^County Subdivisions$")
        feats = _query_counties(service, lid, "GEOID,NAME,POP100,HU100", geometry=False)
        res[yr] = (pd.DataFrame([f["attributes"] for f in feats]), f"{TIGERWEB}/{service}/MapServer/{lid}")
    d20, src20 = res[2020]
    d10, src10 = res[2010]
    df = d20.rename(columns={"GEOID": "geoid", "NAME": "census_name", "POP100": "pop_2020",
                             "HU100": "housing_units_2020"})[["geoid", "census_name", "pop_2020", "housing_units_2020"]]
    df = df.merge(d10.rename(columns={"GEOID": "geoid", "POP100": "pop_2010"})[["geoid", "pop_2010"]],
                  on="geoid", how="left")
    df = df[df["pop_2020"].fillna(0) > 0].copy()
    df.insert(1, "municipality", df["census_name"].map(short_muni_name))
    df.insert(2, "county", df["geoid"].str[2:5].map(COUNTIES))
    df["census_name"] = df["census_name"] + ", " + df["county"] + " County, New Jersey"
    df["pop_change_2010_2020"] = df["pop_2020"] - df["pop_2010"]
    df["pct_change_2010_2020"] = (100 * df["pop_change_2010_2020"] / df["pop_2010"]).round(2)
    df = df.sort_values("geoid")
    df.to_csv(out / "decennial_municipalities.csv", index=False)
    log.record("decennial_municipalities.csv", source=f"{src10} (POP100); {src20} (POP100, HU100)",
               vintage="2010 and 2020 Decennial Census (full counts, no sampling error)", rows=len(df))
    log.log(f"  wrote decennial_municipalities.csv: {len(df)} rows")


def _step_decennial_api(out: Path, log: FetchLog) -> None:
    gin = [f"state:{STATE_FIPS}", f"county:{','.join(COUNTIES)}"]
    d10 = census_get("2010/dec/sf1", ["P001001"], "county subdivision:*", gin)
    d20 = census_get("2020/dec/pl", ["P1_001N", "H1_001N"], "county subdivision:*", gin)
    d10["geoid"] = d10["state"] + d10["county"] + d10["county subdivision"]
    d20["geoid"] = d20["state"] + d20["county"] + d20["county subdivision"]
    df = d20[["geoid", "NAME", "P1_001N", "H1_001N"]].merge(d10[["geoid", "P001001"]], on="geoid", how="left")
    df = df.rename(columns={"NAME": "census_name", "P1_001N": "pop_2020", "H1_001N": "housing_units_2020",
                            "P001001": "pop_2010"})
    for c in ["pop_2020", "housing_units_2020", "pop_2010"]:
        df[c] = _num(df[c])
    df = df[df["pop_2020"].fillna(0) > 0].copy()
    df.insert(1, "municipality", df["census_name"].map(short_muni_name))
    df.insert(2, "county", df["geoid"].str[2:5].map(COUNTIES))
    df["pop_change_2010_2020"] = df["pop_2020"] - df["pop_2010"]
    df["pct_change_2010_2020"] = (100 * df["pop_change_2010_2020"] / df["pop_2010"]).round(2)
    df.to_csv(out / "decennial_municipalities.csv", index=False)
    log.record("decennial_municipalities.csv",
               source=f"{CENSUS_API}/2010/dec/sf1 (P001001); {CENSUS_API}/2020/dec/pl (P1_001N, H1_001N)",
               vintage="2010 and 2020 Decennial Census (full counts, no sampling error)", rows=len(df))
    log.log(f"  wrote decennial_municipalities.csv: {len(df)} rows")


TIGERWEB = "https://tigerweb.geo.census.gov/arcgis/rest/services"


def _arcgis_layer_id(service: str, name_pattern: str) -> int:
    r = http_get(f"{TIGERWEB}/{service}/MapServer", params={"f": "json"})
    for layer in r.json().get("layers", []):
        if re.search(name_pattern, layer.get("name", ""), flags=re.I):
            return int(layer["id"])
    raise RuntimeError(f"no layer matching {name_pattern!r} in {service}")


def _arcgis_query(service: str, layer: int, where: str, fields: str, geometry: bool,
                  page: int = 1000, extra: dict | None = None) -> list[dict]:
    feats: list[dict] = []
    offset = 0
    while True:
        params = {"where": where, "outFields": fields, "returnGeometry": str(geometry).lower(),
                  "f": "geojson" if geometry else "json", "resultOffset": offset,
                  "resultRecordCount": page, "outSR": 4326}
        params.update(extra or {})
        r = http_get(f"{TIGERWEB}/{service}/MapServer/{layer}/query", params=params)
        js = r.json()
        if "error" in js:
            raise RuntimeError(json.dumps(js["error"])[:400])
        batch = js.get("features", [])
        feats.extend(batch)
        more = js.get("exceededTransferLimit") or js.get("properties", {}).get("exceededTransferLimit")
        if not batch or (not more and len(batch) < page):
            break
        offset += len(batch)
    return feats


def _query_counties(service: str, layer: int, fields: str, geometry: bool, **kw) -> list[dict]:
    """Run one ArcGIS query per covered county (some older services mishandle COUNTY IN (...))."""
    feats: list[dict] = []
    for c in COUNTIES:
        feats.extend(_arcgis_query(service, layer, f"STATE='{STATE_FIPS}' AND COUNTY='{c}'", fields, geometry, **kw))
    return feats


def step_boundaries(out: Path, log: FetchLog) -> None:
    for service in ["TIGERweb/Places_CouSub_ConCity_SubMCD", "Census2020/Places_CouSub_ConCity_SubMCD"]:
        try:
            lid = _arcgis_layer_id(service, r"^(2020 Census )?County Subdivisions$")
            feats = _query_counties(service, lid, "*", geometry=True,
                                    extra={"maxAllowableOffset": 0.0002, "geometryPrecision": 5})
            if not feats:
                raise RuntimeError("no features")
            for f in feats:
                p = f["properties"]
                p["municipality"] = short_muni_name(p.get("NAME", p.get("BASENAME", "")))
                p["county"] = COUNTIES.get(str(p.get("COUNTY", p.get("GEOID", "")[2:5])))
            # Drop water-only / zero-population county subdivisions so every feature is a real town.
            feats = [f for f in feats if not str(f["properties"].get("NAME", "")).lower().startswith("county subdivisions not defined")]
            gj = {"type": "FeatureCollection", "features": feats}
            (out / "municipalities.geojson").write_text(json.dumps(gj))
            log.record("municipalities.geojson", source=f"{TIGERWEB}/{service}/MapServer/{lid}",
                       vintage="TIGERweb county subdivisions", rows=len(feats))
            log.log(f"  wrote municipalities.geojson: {len(feats)} features from {service}")
            return
        except Exception as e:
            log.log(f"  boundaries via {service} failed: {e}")
    raise RuntimeError("no boundary service worked")


def step_gazetteer(out: Path, log: FetchLog) -> None:
    base = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer"
    for kind, fname in [("cousubs", "gazetteer_municipalities.csv"), ("tracts", "gazetteer_tracts.csv")]:
        url = f"{base}/2020_gaz_{kind}_{STATE_FIPS}.txt"
        r = http_get(url)
        df = pd.read_csv(io.StringIO(r.text), sep="\t", dtype={"GEOID": str})
        df.columns = [c.strip() for c in df.columns]
        df = df[df["GEOID"].str[:5].isin([STATE_FIPS + c for c in COUNTIES])]
        if kind == "cousubs":
            df.insert(1, "municipality", df["NAME"].map(short_muni_name))
            df = df[~df["NAME"].str.lower().str.startswith("county subdivisions not defined")]
        df.insert(2 if kind == "cousubs" else 1, "county", df["GEOID"].str[2:5].map(COUNTIES))
        df.to_csv(out / fname, index=False)
        log.record(fname, source=url, vintage="2020 Census Gazetteer", rows=len(df))
        log.log(f"  wrote {fname}: {len(df)} rows")


def step_blocks(out: Path, log: FetchLog) -> None:
    """2020 census blocks: internal point + total population, tagged with municipality."""
    feats = None
    src = ""
    for service in ["TIGERweb/Tracts_Blocks", "Census2020/Tracts_Blocks"]:
        try:
            lid = _arcgis_layer_id(service, r"^2020 Census Blocks$|^Census Blocks$")
            feats = _query_counties(service, lid, "GEOID,POP100,HU100,INTPTLAT,INTPTLON", geometry=False,
                                    page=2000)
            src = f"{TIGERWEB}/{service}/MapServer/{lid}"
            if feats:
                break
        except Exception as e:
            log.log(f"  blocks via {service} failed: {e}")
    if not feats:
        raise RuntimeError("no block service worked")
    rows = [f["attributes"] for f in feats]
    df = pd.DataFrame(rows)
    df = df.rename(columns={"GEOID": "geoid", "POP100": "pop", "HU100": "housing_units",
                            "INTPTLAT": "lat", "INTPTLON": "lon"})
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["tract_geoid"] = df["geoid"].str[:11]
    df["county"] = df["geoid"].str[2:5].map(COUNTIES)
    df = df.dropna(subset=["lat", "lon"])
    # Tag municipality by point-in-polygon when boundaries exist.
    bpath = out / "municipalities.geojson"
    if bpath.exists():
        gj = json.loads(bpath.read_text())
        df["municipality"] = assign_municipality(df["lat"].to_numpy(), df["lon"].to_numpy(), gj)
    df.to_csv(out / "blocks_2020.csv", index=False)
    log.record("blocks_2020.csv", source=src, vintage="2020 Decennial Census blocks (POP100, internal points)",
               rows=len(df), total_pop=int(df["pop"].sum()))
    log.log(f"  wrote blocks_2020.csv: {len(df)} blocks, pop {int(df['pop'].sum())}")


def assign_municipality(lats, lons, gj: dict) -> list[str | None]:
    names: list[str | None] = []
    feats = gj["features"]
    boxes = []
    for f in feats:
        xs, ys = [], []
        _collect_coords(f["geometry"]["coordinates"], xs, ys)
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    for lat, lon in zip(lats, lons):
        hit = None
        for f, (x0, y0, x1, y1) in zip(feats, boxes):
            if x0 <= lon <= x1 and y0 <= lat <= y1 and point_in_geojson_geometry(lon, lat, f["geometry"]):
                hit = f["properties"]["municipality"]
                break
        names.append(hit)
    return names


def _collect_coords(c, xs, ys):
    if isinstance(c[0], (int, float)):
        xs.append(c[0]); ys.append(c[1])
    else:
        for cc in c:
            _collect_coords(cc, xs, ys)


GTFS_CANDIDATES = {
    "bus": [
        "https://files.mobilitydatabase.org/mdb-508/latest.zip",
        "https://files.mobilitydatabase.org/mdb-508/mdb-508-202611260001/mdb-508-202611260001.zip",
    ],
    "rail": [
        "https://files.mobilitydatabase.org/mdb-509/latest.zip",
        "https://files.mobilitydatabase.org/mdb-509/mdb-509-202611280001/mdb-509-202611280001.zip",
    ],
    # PATH (Port Authority Trans-Hudson): Newark, Harrison, Journal Square, Grove St, Exchange Pl, Newport, Hoboken.
    "path": [
        "https://files.mobilitydatabase.org/mdb-3696/latest.zip",
        "https://files.mobilitydatabase.org/mdb-517/latest.zip",
    ],
}
ROUTE_TYPE_MODE = {0: "light rail", 1: "subway", 2: "rail", 3: "bus"}


def step_gtfs(out: Path, log: FetchLog) -> None:
    gj_path = out / "municipalities.geojson"
    gj = json.loads(gj_path.read_text()) if gj_path.exists() else None
    frames = []
    sources = []
    for feed, urls in GTFS_CANDIDATES.items():
        env = os.environ.get(f"GTFS_{feed.upper()}_URL")
        if env:
            urls = [env] + urls
        content = None
        for url in urls:
            try:
                log.log(f"  GTFS {feed}: trying {url}")
                content = http_get(url, timeout=300, retries=2).content
                sources.append(url)
                break
            except Exception as e:
                log.log(f"  GTFS {feed}: {e}")
        if content is None:
            log.manifest["errors"][f"gtfs_{feed}"] = "all candidate URLs failed"
            continue
        frames.append(summarise_gtfs(zipfile.ZipFile(io.BytesIO(content)), feed, gj, log))
    if not frames:
        raise RuntimeError("no GTFS feed could be downloaded")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "transit_stops.csv", index=False)
    log.record("transit_stops.csv", source="; ".join(sources),
               vintage="NJ Transit bus and rail GTFS, PATH GTFS (Mobility Database mirror)", rows=len(df),
               note="Derived from NJ TRANSIT and PATH GTFS; subject to NJ TRANSIT's developer data terms.")
    log.log(f"  wrote transit_stops.csv: {len(df)} stops")


def summarise_gtfs(z: zipfile.ZipFile, feed: str, gj: dict | None, log: FetchLog) -> pd.DataFrame:
    def read(name, **kw):
        with z.open(name) as fh:
            return pd.read_csv(fh, dtype=str, **kw)

    stops = read("stops.txt")
    stops["lat"] = pd.to_numeric(stops["stop_lat"])
    stops["lon"] = pd.to_numeric(stops["stop_lon"])
    # Generous bounding box around the covered counties first, then exact polygon test.
    box = stops[(stops.lat.between(40.24, 40.96)) & (stops.lon.between(-74.67, -73.96))].copy()
    if gj is not None:
        box["municipality"] = assign_municipality(box["lat"].to_numpy(), box["lon"].to_numpy(), gj)
        box = box[box["municipality"].notna()].copy()
        county_of = {f["properties"]["municipality"]: f["properties"].get("county") for f in gj["features"]}
        box["county"] = box["municipality"].map(county_of)
    else:
        box["municipality"] = None
        box["county"] = None
    ids = set(box["stop_id"])
    routes = read("routes.txt")
    trips = read("trips.txt", usecols=lambda c: c in {"trip_id", "route_id", "service_id"})
    # Count weekday trips: services active on a Wednesday in calendar or calendar_dates.
    weekday_services = _weekday_services(z)
    st_iter = None
    with z.open("stop_times.txt") as fh:
        st_iter = pd.read_csv(fh, dtype=str, usecols=["trip_id", "stop_id"], chunksize=500_000)
        parts = [c[c["stop_id"].isin(ids)] for c in st_iter]
    st = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["trip_id", "stop_id"])
    st = st.merge(trips, on="trip_id", how="left").merge(
        routes[["route_id", "route_short_name", "route_long_name", "route_type"]], on="route_id", how="left")
    st["route_label"] = st["route_short_name"].fillna("").where(st["route_short_name"].fillna("") != "",
                                                                st["route_long_name"])
    if weekday_services:
        wk = st[st["service_id"].isin(weekday_services)]
        trips_per_stop = wk.groupby("stop_id")["trip_id"].nunique()
    else:
        trips_per_stop = st.groupby("stop_id")["trip_id"].nunique()
    agg = st.groupby("stop_id").agg(
        routes=("route_label", lambda s: ";".join(sorted({str(x) for x in s if str(x) not in ("", "nan")}))),
        route_type=("route_type", lambda s: s.mode().iat[0] if len(s.mode()) else None),
    )
    box = box.merge(agg, left_on="stop_id", right_index=True, how="left")
    box["weekday_trips"] = box["stop_id"].map(trips_per_stop).fillna(0).astype(int)
    rt = pd.to_numeric(box["route_type"], errors="coerce")
    box["mode"] = rt.map(ROUTE_TYPE_MODE).fillna("rail" if feed == "rail" else "bus")
    if feed == "path":
        box["mode"] = "path"
        box = box[box["stop_id"].isin(set(st["stop_id"]))]  # drop parent/place records with no service
    box["feed"] = feed
    log.log(f"  GTFS {feed}: {len(box)} stops in the covered counties")
    cols = ["stop_id", "stop_name", "lat", "lon", "mode", "feed", "routes", "weekday_trips", "municipality", "county"]
    return box[cols]


def _weekday_services(z: zipfile.ZipFile) -> set[str]:
    names = set(z.namelist())
    services: set[str] = set()
    if "calendar.txt" in names:
        with z.open("calendar.txt") as fh:
            cal = pd.read_csv(fh, dtype=str)
        if len(cal):
            services |= set(cal.loc[cal["wednesday"] == "1", "service_id"])
    if not services and "calendar_dates.txt" in names:
        with z.open("calendar_dates.txt") as fh:
            cd = pd.read_csv(fh, dtype=str)
        cd = cd[cd["exception_type"] == "1"].copy()
        cd["dow"] = pd.to_datetime(cd["date"], format="%Y%m%d").dt.dayofweek
        wed = cd[cd["dow"] == 2]
        if len(wed):
            busiest = wed.groupby("date")["service_id"].nunique().idxmax()
            services = set(wed.loc[wed["date"] == busiest, "service_id"])
    return services


EPA_WALK = "https://geodata.epa.gov/arcgis/rest/services/OA/WalkabilityIndex/MapServer/0"
WALK_FIELDS = ["GEOID10", "COUNTYFP", "NatWalkInd", "D2B_Ranked", "D3B_Ranked", "D4A_Ranked", "D2A_Ranked",
               "D3B", "D4A", "TotPop", "Ac_Land"]


def step_walkability(out: Path, log: FetchLog) -> None:
    """EPA National Walkability Index by 2010 block group, linked to 2020 blocks by point-in-polygon.

    Writes walkability_blockgroups.csv (one row per block group: index and its three ranked inputs) and adds
    a walk_bg column to blocks_2020.csv so tools can population-weight the index over any town or circle.
    """
    feats: list[dict] = []
    for c in COUNTIES:
        offset = 0
        while True:
            params = {"where": f"STATEFP='{STATE_FIPS}' AND COUNTYFP='{c}'", "outFields": ",".join(WALK_FIELDS),
                      "returnGeometry": "true", "f": "geojson", "outSR": 4326, "resultOffset": offset,
                      "resultRecordCount": 1000, "maxAllowableOffset": 0.0001, "geometryPrecision": 5}
            js = http_get(f"{EPA_WALK}/query", params=params).json()
            if "error" in js:
                raise RuntimeError(json.dumps(js["error"])[:400])
            batch = js.get("features", [])
            feats.extend(batch)
            more = js.get("exceededTransferLimit") or js.get("properties", {}).get("exceededTransferLimit")
            if not batch or (not more and len(batch) < 1000):
                break
            offset += len(batch)
    if not feats:
        raise RuntimeError("no walkability features")
    rows, boxes, geoms = [], [], []
    for f in feats:
        p = f["properties"]
        xs, ys = [], []
        _collect_coords(f["geometry"]["coordinates"], xs, ys)
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
        geoms.append(f["geometry"])
        rows.append({"bg_geoid": p["GEOID10"], "county": COUNTIES.get(p["COUNTYFP"]),
                     "walk_index": p["NatWalkInd"], "intersection_rank": p["D3B_Ranked"],
                     "transit_distance_rank": p["D4A_Ranked"], "job_mix_rank": p["D2B_Ranked"],
                     "job_household_mix_rank": p["D2A_Ranked"], "intersection_density": p["D3B"],
                     "transit_distance_m": p["D4A"], "pop_2018": p["TotPop"], "land_acres": p["Ac_Land"],
                     "lat": (min(ys) + max(ys)) / 2, "lon": (min(xs) + max(xs)) / 2})
    bg = pd.DataFrame(rows)
    bpath = out / "blocks_2020.csv"
    b = pd.read_csv(bpath, dtype={"geoid": str, "tract_geoid": str})
    ids = bg["bg_geoid"].tolist()
    hits, nearest = [], 0
    blat, blon = bg["lat"].to_numpy(), bg["lon"].to_numpy()
    for lat, lon in zip(b["lat"].to_numpy(), b["lon"].to_numpy()):
        hit = None
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 <= lon <= x1 and y0 <= lat <= y1 and point_in_geojson_geometry(lon, lat, geoms[i]):
                hit = ids[i]
                break
        if hit is None:  # point on a generalized edge or in water: use the nearest block group
            nearest += 1
            hit = ids[int(((blat - lat) ** 2 + ((blon - lon) * 0.76) ** 2).argmin())]
        hits.append(hit)
    b["walk_bg"] = hits
    b.to_csv(bpath, index=False)
    pop = b.groupby("walk_bg")["pop"].sum()
    bg["pop_2020"] = bg["bg_geoid"].map(pop).fillna(0).astype(int)
    muni = b.groupby("walk_bg")["municipality"].agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    bg.insert(2, "municipality", bg["bg_geoid"].map(muni))
    bg = bg.drop(columns=["lat", "lon"]).sort_values("bg_geoid").round(3)
    bg.to_csv(out / "walkability_blockgroups.csv", index=False)
    log.record("walkability_blockgroups.csv", source=EPA_WALK,
               vintage="EPA Smart Location Database v3 / National Walkability Index (2010 block groups; 2017-2020 inputs)",
               rows=len(bg))
    old = json.loads((out / "manifest.json").read_text()).get("files", {}) if (out / "manifest.json").exists() else {}
    log.record("blocks_2020.csv", **{**old.get("blocks_2020.csv", {}), **log.manifest["files"].get("blocks_2020.csv", {}),
                                     "walk_bg": "2010 block group (EPA walkability) containing each block's internal point"})
    log.log(f"  wrote walkability_blockgroups.csv: {len(bg)} block groups; {nearest} blocks matched to the nearest one")


MIDDLESEX_GIS = "https://services.arcgis.com/BnY3izA2Kwu6jVHq/arcgis/rest/services"
MIDDLESEX_PORTAL = "https://middlesex-county-gis-open-data-portal-middlesexcounty.hub.arcgis.com"
RIDE_SERVICE = f"{MIDDLESEX_GIS}/RIDE_MCAT_Shuttle_Routes_and_Stops/FeatureServer"
RIDE_PDF = "https://www.arcgis.com/sharing/rest/content/items/{}/data"
# Weekday timetables transcribed from the county's PDF schedules (Sept 2024; ArcGIS items
# 94837887b59b474188cdf170c001a6ad for M1 and c5b676eb5e2c4f90911c9a87bfe4b07a for M7). Each direction lists its
# timepoints, then one row of times per trip ("" = the trip skips that timepoint; "d" suffix = drop-off only).
# A timepoint can stand for several GIS stops (the M7's "Shoregate / YMCA / McCarthy Towers").
RIDE_TIMETABLE = {
    "M1": {
        "name": "New Brunswick Train Station - Jamesburg / Exit 8A",
        "pdf": "94837887b59b474188cdf170c001a6ad",
        "directions": [
            {"to": "Jamesburg",
             "timepoints": ["Somerset St. and George St.", "Livingston Ave. and New St.", "Brunswick Shopping Center",
                            "Rt. 130 and Distribution Way", "Rt. 130 and Rt. 522 / Ridge Rd.",
                            "Gavett Dr. and Prospect Plains Rd.", "Rossmorr Dr. and Forsgate Dr.",
                            "Jamesburg Veterans Memorial Park"],
             "trips": [["6:55", "7:00", "", "7:15", "7:20", "7:45", "", "7:55"],
                       ["9:00", "9:06", "9:23", "9:35", "9:40", "", "9:50", "9:55"],
                       ["11:00", "11:06", "11:23", "11:35", "11:40", "", "11:50", "11:55"],
                       ["13:00", "13:06", "13:23", "13:35", "13:40", "", "13:50", "13:55"],
                       ["15:00", "15:06", "15:23", "15:35", "15:40", "", "15:50", "15:55"]]},
            {"to": "New Brunswick",
             "timepoints": ["Jamesburg Veterans Memorial Park", "Rossmorr Dr. and Forsgate Dr.",
                            "Gavett Dr. and Prospect Plains Rd.", "Rt. 130 and Rt. 522 / Ridge Rd.",
                            "Rt. 130 and Distribution Way", "Brunswick Shopping Center", "Livingston Ave. and New St.",
                            "Somerset St. and George St."],
             "trips": [["8:00", "8:07", "", "8:15", "8:20", "8:33", "8:51", "8:55"],
                       ["10:00", "10:07", "", "10:15", "10:20", "10:33", "10:51", "10:55"],
                       ["12:00", "12:07", "", "12:15", "12:20", "12:30", "12:51", "12:55"],
                       ["14:00", "14:07", "", "14:15", "14:20", "14:33", "14:51", "14:55"],
                       ["", "", "16:05", "16:15", "16:20", "", "16:45", "16:50"]]},
        ]},
    "M7": {
        "name": "South Amboy Rail Station - Brunswick Square Mall",
        "pdf": "c5b676eb5e2c4f90911c9a87bfe4b07a",
        "directions": [
            {"to": "Brunswick Square Mall",
             "timepoints": ["South Amboy Rail", "Shoregate|South Amboy YMCA|McCarthy Towers",
                            "Bordentown Ave. and GSP Commuter", "Old Bridge Transit Center",
                            "Bordentown Ave. and Cheesequake Rd.", "Winding Woods Apartments",
                            "Willett Manor / SR Landing", "Brunswick Square Mall"],
             "trips": [["6:45", "", "6:55", "7:05", "7:10", "7:15", "", ""],
                       ["7:45", "", "7:55", "8:05", "8:10", "8:15", "", ""],
                       ["9:00", "9:05", "9:10", "", "9:22", "9:30", "9:35", "9:50"],
                       ["12:00", "12:05", "12:10", "12:15", "12:22", "12:30", "12:35", "12:50"],
                       ["14:00", "14:05", "14:10", "14:15", "14:22", "14:30", "14:35", "14:50"],
                       ["16:15", "", "16:25", "16:35", "16:40", "16:45", "", ""],
                       ["17:15", "", "17:25", "17:35", "17:40", "17:45", "", ""],
                       ["18:15", "", "18:25", "18:35", "18:40d", "18:45d", "", ""]]},
            {"to": "South Amboy",
             "timepoints": ["Brunswick Square Mall", "Willett Manor / SR Landing", "Winding Woods Apartments",
                            "Bordentown Ave. and Cheesequake Rd.", "Old Bridge Transit Center",
                            "Bordentown Ave. and GSP Commuter", "Shoregate|South Amboy YMCA|McCarthy Towers",
                            "South Amboy Rail"],
             # The PDF prints 5:50 pm at Bordentown Ave./GSP on the 4:45 pm trip, between 5:00 and 5:15: a typo
             # for 5:05, kept as printed apart from that.
             "trips": [["", "", "6:15", "6:20", "6:30", "6:40", "", "6:45"],
                       ["", "", "7:15", "7:20", "7:30", "7:40", "", "7:45"],
                       ["", "", "8:15", "8:20", "8:30", "8:40", "", "8:45"],
                       ["10:00", "10:10", "10:15", "10:25", "10:30", "10:35", "10:45", "10:50"],
                       ["13:00", "13:10", "13:15", "13:25", "13:30", "13:35", "13:45", "13:50"],
                       ["15:00", "15:10", "15:15", "15:25", "15:30", "15:35", "15:45", "15:50"],
                       ["", "", "16:45", "16:50", "17:00", "17:05", "", "17:15"],
                       ["", "", "17:45", "17:50", "18:00", "18:10", "", "18:15"]]},
        ]},
}
# Community facility layers on the county's open data portal: kind -> (layer, name, address, town field).
MIDDLESEX_FACILITIES = {
    "library": ("Middlesex_County_Libraries/FeatureServer/0", "Library", "Address", "Municipality"),
    "food_pantry": ("AccessingHealthyFoodsEnglishUpdate/FeatureServer/7", "Pantry", "Address", "Town"),
    "supermarket": ("AccessingHealthyFoodsEnglishUpdate/FeatureServer/5", "Grocery", "Address", "Town"),
    "grocery_or_bodega": ("AccessingHealthyFoodsEnglishUpdate/FeatureServer/2", "Grocery", "Address", "Town"),
    "farm_market": ("AccessingHealthyFoodsEnglishUpdate/FeatureServer/6", "Farm_Name", "Address", "Town"),
    "senior_meal_site": ("AccessingHealthyFoodsEnglishUpdate/FeatureServer/19", "USER_Site_", "USER_Addre", "USER_Munic"),
    "senior_center": ("Resource_Directory_Locations_Group_Layer/FeatureServer/10", "USER_Facility_Name",
                      "USER_Address_1", "USER_City"),
    "community_center": ("Community_Centers_Middlesex_County_7_2_24/FeatureServer/0", "Name", "Address", "Municipality"),
    "county_park": ("ParkLocatorTESTING/FeatureServer/1", "name", "fulladdr", "municipality"),
    "municipal_hall": ("Municipal_Halls/FeatureServer/0", "Label", "Address", "City"),
}


def _county_gis_query(layer_url: str) -> list[dict]:
    feats, offset = [], 0
    while True:
        js = http_get(f"{layer_url}/query", params={
            "where": "1=1", "outFields": "*", "returnGeometry": "true", "outSR": 4326, "f": "geojson",
            "resultOffset": offset, "resultRecordCount": 1000}).json()
        if "error" in js:
            raise RuntimeError(json.dumps(js["error"])[:400])
        batch = js.get("features", [])
        feats.extend(batch)
        if not batch or not (js.get("exceededTransferLimit") or js.get("properties", {}).get("exceededTransferLimit")):
            return feats
        offset += len(batch)


def _hhmm(t: str) -> int:
    h, m = t.rstrip("d").split(":")
    return int(h) * 60 + int(m)


def _clock(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{(h - 1) % 12 + 1}:{m:02d} {'am' if h < 12 else 'pm'}"


def _place_points(df: pd.DataFrame, gj: dict) -> pd.DataFrame:
    """Municipality and county of each point; points in a gap between generalized town outlines take the
    town of the nearest 2020 block if it is within 0.2 mi."""
    df = df.copy()
    df["municipality"] = assign_municipality(df["lat"].to_numpy(), df["lon"].to_numpy(), gj)
    miss = df["municipality"].isna()
    if miss.any():
        b = pd.read_csv(Path(DATA_DIR) / "blocks_2020.csv", usecols=["lat", "lon", "municipality"]).dropna()
        for i in df.index[miss]:
            d = ((b["lat"] - df.at[i, "lat"]) ** 2 + ((b["lon"] - df.at[i, "lon"]) * 0.76) ** 2) ** 0.5 * 69.0
            j = d.idxmin()
            if d[j] <= 0.2:
                df.at[i, "municipality"] = b.at[j, "municipality"]
    county_of = {f["properties"]["municipality"]: f["properties"].get("county") for f in gj["features"]}
    df["county"] = df["municipality"].map(county_of)
    return df


def step_middlesex(out: Path, log: FetchLog) -> None:
    """Middlesex County open GIS data: RIDE shuttle stops/routes (+ transcribed timetables) and facilities."""
    gj = json.loads((out / "municipalities.geojson").read_text())
    # --- RIDE shuttle stops and timetable summary
    rows = []
    for layer in (0, 1):
        for f in _county_gis_query(f"{RIDE_SERVICE}/{layer}"):
            p, (lon, lat) = f["properties"], f["geometry"]["coordinates"]
            rows.append({"route": p["Route"], "stop_name": p["STOP"].strip(), "lat": round(lat, 6), "lon": round(lon, 6),
                         "county_label": p.get("Municipality")})
    stops = pd.DataFrame(rows)
    times: dict[tuple[str, str], list[str]] = {}
    for route, tt in RIDE_TIMETABLE.items():
        for d in tt["directions"]:
            for trip in d["trips"]:
                for tp, t in zip(d["timepoints"], trip):
                    if t:
                        for stop in tp.split("|"):
                            times.setdefault((route, stop), []).append(t)
    missing = sorted({k for k in times} - set(zip(stops["route"], stops["stop_name"])))
    if missing:
        raise RuntimeError(f"timetable stops not in the GIS layer: {missing}")
    stops["weekday_stops"] = [len(times.get((r, s), [])) for r, s in zip(stops["route"], stops["stop_name"])]
    stops["first_time"] = [_clock(min(map(_hhmm, times[(r, s)]))) if (r, s) in times else ""
                           for r, s in zip(stops["route"], stops["stop_name"])]
    stops["last_time"] = [_clock(max(map(_hhmm, times[(r, s)]))) if (r, s) in times else ""
                          for r, s in zip(stops["route"], stops["stop_name"])]
    stops["route_name"] = stops["route"].map({r: tt["name"] for r, tt in RIDE_TIMETABLE.items()})
    stops = _place_points(stops, gj)
    stops.to_csv(out / "ride_shuttle_stops.csv", index=False)
    log.record("ride_shuttle_stops.csv", source=f"{RIDE_SERVICE} (layers 0-1); timetables: "
               + ", ".join(RIDE_PDF.format(tt["pdf"]) for tt in RIDE_TIMETABLE.values()),
               vintage="RIDE (formerly MCAT) community shuttle, Middlesex County Division of GIS, schedules Sept 2024",
               rows=len(stops), portal=MIDDLESEX_PORTAL)
    # --- route lines (the M1 has two extra segments in the "Extra Route" layer)
    feats = []
    for layer in (2, 3, 4):
        for f in _county_gis_query(f"{RIDE_SERVICE}/{layer}"):
            route = f["properties"]["ROUTE"].split()[0]
            g = f["geometry"]
            parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
            for part in parts:
                feats.append({"type": "Feature", "properties": {"route": route, "layer": layer},
                              "geometry": {"type": "LineString",
                                           "coordinates": [[round(x, 6), round(y, 6)] for x, y, *_ in part]}})
    (out / "ride_shuttle_routes.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    log.record("ride_shuttle_routes.geojson", source=f"{RIDE_SERVICE} (layers 2-4)",
               vintage="RIDE shuttle route lines, Middlesex County Division of GIS (Sept 2024)", rows=len(feats))
    # --- facilities
    frames = []
    for kind, (layer, name_f, addr_f, town_f) in MIDDLESEX_FACILITIES.items():
        recs = []
        for f in _county_gis_query(f"{MIDDLESEX_GIS}/{layer}"):
            if not f.get("geometry"):
                continue
            p, (lon, lat) = f["properties"], f["geometry"]["coordinates"][:2]
            recs.append({"kind": kind, "name": str(p.get(name_f) or "").strip(),
                         "address": str(p.get(addr_f) or "").strip(), "town_label": str(p.get(town_f) or "").strip(),
                         "lat": round(lat, 6), "lon": round(lon, 6)})
        df = pd.DataFrame(recs).drop_duplicates(subset=["name", "lat", "lon"])
        log.log(f"  {kind}: {len(df)} features from {layer}")
        frames.append(df)
    fac = _place_points(pd.concat(frames, ignore_index=True), gj)
    outside = fac["county"] != "Middlesex"
    log.log(f"  dropped {int(outside.sum())} facilities outside Middlesex County")
    fac = fac[~outside].sort_values(["kind", "municipality", "name"]).reset_index(drop=True)
    fac.to_csv(out / "middlesex_facilities.csv", index=False)
    log.record("middlesex_facilities.csv", source="; ".join(f"{MIDDLESEX_GIS}/{v[0]}" for v in MIDDLESEX_FACILITIES.values()),
               vintage="Middlesex County Division of GIS open data (layers edited 2024-2026)", rows=len(fac),
               portal=MIDDLESEX_PORTAL, counts=fac["kind"].value_counts().to_dict())
    log.log(f"  wrote ride_shuttle_stops.csv ({len(stops)}), ride_shuttle_routes.geojson ({len(feats)} lines), "
            f"middlesex_facilities.csv ({len(fac)})")


STEPS = ["boundaries", "gazetteer", "acs", "decennial", "blocks", "gtfs", "walkability", "middlesex"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA_DIR))
    ap.add_argument("--only", default=",".join(STEPS))
    ap.add_argument("--acs-years", default="2024,2023")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = FetchLog(out)
    years = [int(y) for y in args.acs_years.split(",")]
    ok = True
    for step in [s for s in STEPS if s in args.only.split(",")]:
        log.log(f"== step {step}")
        try:
            if step == "acs":
                step_acs(out, log, years)
            elif step == "decennial":
                step_decennial(out, log)
            elif step == "boundaries":
                step_boundaries(out, log)
            elif step == "gazetteer":
                step_gazetteer(out, log)
            elif step == "blocks":
                step_blocks(out, log)
            elif step == "gtfs":
                step_gtfs(out, log)
            elif step == "walkability":
                step_walkability(out, log)
            elif step == "middlesex":
                step_middlesex(out, log)
        except Exception as e:
            ok = False
            log.log(f"!! step {step} FAILED: {e}")
            log.log(traceback.format_exc())
            log.manifest["errors"][step] = str(e)
    log.save()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
