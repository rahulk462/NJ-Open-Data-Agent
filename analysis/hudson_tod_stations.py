"""Hudson County TOD station table.

For every rail, light rail (HBLR) and PATH station in Hudson County, estimate who lives within a
quarter mile and a half mile: residents, seniors (65+), children (under 18), households without a
car, and the EPA walkability index of the half-mile area. Uses the same processed data and the
same methods as the agent's population_near and walkability tools.

Run from the repository root:  python analysis/hudson_tod_stations.py
Writes analysis/output/hudson_tod_stations.csv and .md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from essex_agent import places  # noqa: E402
from essex_agent.data import store  # noqa: E402
from essex_agent.geo import haversine_miles  # noqa: E402

OUT = ROOT / "analysis" / "output"
RADII = (0.25, 0.5)

# Stations within this distance of each other are one station complex (shared platforms/concourse).
MERGE_MI = 0.15

# 9th Street-Congress Street (HBLR) is in the NJ TRANSIT rail GTFS (stop_id 38442) but falls in a gap
# between the generalised TIGERweb town outlines, so the processed stop file drops it. Added by hand
# with its GTFS coordinates. It sits on the Hoboken / Jersey City line; NJ TRANSIT lists it in Hoboken.
EXTRA = [dict(name="9th Street-Congress Street", lat=40.748867, lon=-74.038522, mode="light rail",
              municipality="Hoboken")]
# Town corrections where the generalised outlines put a station in the wrong town.
TOWN_FIX = {"2nd Street": "Hoboken"}

MODE_LABEL = {"rail": "NJ TRANSIT rail", "light rail": "HBLR", "path": "PATH"}


def hudson_stations() -> pd.DataFrame:
    rows = []
    for s in places.stations().values():
        if s.municipality and places.county_of(s.municipality) == "Hudson":
            name = s.name.replace(" (PATH)", "").replace(" (Light Rail)", "").replace(
                " (Light Rail, Jersey City)", "")
            rows.append(dict(name=name, lat=s.lat, lon=s.lon, mode=s.mode,
                             municipality=TOWN_FIX.get(name, s.municipality)))
    rows += EXTRA
    st = pd.DataFrame(rows)
    # Group co-located stations into complexes (single-link within MERGE_MI).
    n = len(st)
    grp = list(range(n))

    def find(i):
        while grp[i] != i:
            grp[i] = grp[grp[i]]
            i = grp[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if haversine_miles(st.lat[i], st.lon[i], st.lat[j], st.lon[j]) <= MERGE_MI:
                grp[find(i)] = find(j)
    st["g"] = [find(i) for i in range(n)]
    order = {"rail": 0, "path": 1, "light rail": 2}
    out = []
    for _, g in st.groupby("g"):
        g = g.sort_values("mode", key=lambda m: m.map(order))
        names = list(dict.fromkeys(g["name"]))
        name = min(names, key=len) if len(names) > 1 else names[0]
        if name == "Hoboken":
            name = "Hoboken Terminal"
        out.append(dict(station=name,
                        services=" + ".join(dict.fromkeys(MODE_LABEL[m] for m in g["mode"])),
                        municipality=g["municipality"].iloc[0],
                        lat=g["lat"].mean(), lon=g["lon"].mean(), n_platforms=len(g)))
    return pd.DataFrame(out)


def block_table() -> pd.DataFrame:
    b = store.blocks_walk().copy()
    t = store.acs("tract")[["geoid", "housing_units", "households_no_vehicle"]].rename(columns={"geoid": "tract_geoid"})
    b = b.merge(t, on="tract_geoid", how="left")
    # Zero-car households: block housing units x tract (households without a vehicle / housing units).
    rate = (b["households_no_vehicle"] / b["housing_units_y"]).where(b["housing_units_y"] > 0, 0.0).fillna(0.0)
    b["hh_no_car_est"] = b["housing_units_x"] * rate
    tr = store.acs("tract")[["geoid", "households", "housing_units"]].rename(columns={"geoid": "tract_geoid"})
    occ = b[["tract_geoid"]].merge(tr, on="tract_geoid", how="left")
    occ_rate = (occ["households"] / occ["housing_units"]).where(occ["housing_units"] > 0, 0.0).fillna(0.0)
    b["hh_est"] = b["housing_units_x"].to_numpy() * occ_rate.to_numpy()
    return b


def summarise(b: pd.DataFrame, mask: np.ndarray) -> dict:
    x = b[mask]
    return dict(pop=float(x["pop"].sum()), seniors=float(x["pop_65_plus_est"].sum()),
                children=float(x["pop_under_18_est"].sum()), hh=float(x["hh_est"].sum()),
                hh_no_car=float(x["hh_no_car_est"].sum()))


def walk(b: pd.DataFrame, mask: np.ndarray) -> dict:
    x = b[mask & (b["pop"] > 0).to_numpy()]
    r = store._walk_summary(x, pd.Series("x", index=x.index)).iloc[0]
    return dict(walk_index=float(r["walk_index"]), walk_category=store.walk_category(float(r["walk_index"])),
                pct_most_walkable=float(r["pct_most_walkable"]))


def main() -> pd.DataFrame:
    st = hudson_stations()
    b = block_table()
    blat, blon = b["lat"].to_numpy(), b["lon"].to_numpy()
    rows, union = [], {r: np.zeros(len(b), dtype=bool) for r in RADII}
    for _, s in st.iterrows():
        d = haversine_miles(s.lat, s.lon, blat, blon)
        row = dict(station=s.station, services=s.services, municipality=s.municipality,
                   lat=round(s.lat, 5), lon=round(s.lon, 5))
        for r in RADII:
            m = d <= r
            union[r] |= m
            tag = "q" if r == 0.25 else "h"
            for k, v in summarise(b, m).items():
                row[f"{k}_{tag}"] = v
        row.update(walk(b, d <= 0.5))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["municipality", "station"]).reset_index(drop=True)
    tot = dict(station="All stations (unique residents, no double counting)", services="", municipality="Hudson County",
               lat=np.nan, lon=np.nan)
    for r in RADII:
        tag = "q" if r == 0.25 else "h"
        for k, v in summarise(b, union[r]).items():
            tot[f"{k}_{tag}"] = v
    tot.update(walk(b, union[0.5]))
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    for tag in ("q", "h"):
        df[f"pct_no_car_{tag}"] = 100 * df[f"hh_no_car_{tag}"] / df[f"hh_{tag}"]
    OUT.mkdir(parents=True, exist_ok=True)
    num = [c for c in df.columns if c.split("_")[0] in ("pop", "seniors", "children", "hh")]
    out = df.copy()
    out[num] = out[num].round(0)
    out[["walk_index", "pct_most_walkable", "pct_no_car_q", "pct_no_car_h"]] = out[
        ["walk_index", "pct_most_walkable", "pct_no_car_q", "pct_no_car_h"]].round(1)
    out.to_csv(OUT / "hudson_tod_stations.csv", index=False)

    def r10(v):
        return f"{int(round(v, -1)):,}"
    lines = ["| Station | Services | Town | Residents ¼ mi | Residents ½ mi | Seniors 65+ ¼ / ½ | "
             "Children <18 ¼ / ½ | Car-free households ¼ / ½ (% of households) | Walkability ½ mi (EPA, 1-20) |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for _, r in out.iterrows():
        lines.append(f"| {r.station} | {r.services} | {r.municipality} | {int(r.pop_q):,} | {int(r.pop_h):,} | "
                     f"{r10(r.seniors_q)} / {r10(r.seniors_h)} | {r10(r.children_q)} / {r10(r.children_h)} | "
                     f"{r10(r.hh_no_car_q)} / {r10(r.hh_no_car_h)} ({r.pct_no_car_q:.0f}% / {r.pct_no_car_h:.0f}%) | "
                     f"{r.walk_index:.1f} ({r.walk_category}) |")
    (OUT / "hudson_tod_stations.md").write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    pd.set_option("display.width", 250)
    print(o.drop(columns=["lat", "lon"]).to_string())
