"""Constants for the agent's scope: Essex, Hudson, Middlesex and Union counties, NJ."""
from __future__ import annotations

import os
from pathlib import Path

STATE_FIPS = "34"
# Covered counties: FIPS code -> short name. "Essex County" etc. are resolved from these.
COUNTIES: dict[str, str] = {"013": "Essex", "017": "Hudson", "023": "Middlesex", "039": "Union"}
COUNTY_NAMES = [f"{c} County" for c in COUNTIES.values()]
SCOPE_NAME = "Essex, Hudson, Middlesex and Union counties, NJ"


def county_where() -> str:
    """ArcGIS where-clause selecting the covered counties."""
    return f"STATE='{STATE_FIPS}' AND COUNTY IN ({','.join(repr(c) for c in COUNTIES)})"


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ESSEX_DATA_DIR", REPO_ROOT / "data" / "processed"))
OUTPUT_DIR = Path(os.environ.get("ESSEX_OUTPUT_DIR", REPO_ROOT / "outputs"))

# The 80 municipalities of the covered counties. Keys are the short names people use;
# values are extra aliases (well-known unincorporated sections and alternative spellings).
# The Census names (e.g. "Newark city") are matched to these by stripping the legal suffix.
# No two towns in the four counties share a name. "Union Township" and "Middlesex Borough"
# keep their suffix so they are not confused with Union County and Middlesex County.
MUNICIPALITIES_BY_COUNTY: dict[str, dict[str, list[str]]] = {
    "Essex": {
        "Belleville": [],
        "Bloomfield": [],
        "Caldwell": [],
        "Cedar Grove": [],
        "City of Orange": ["Orange", "Orange city", "Orange township"],
        "East Orange": [],
        "Essex Fells": [],
        "Fairfield": [],
        "Glen Ridge": [],
        "Irvington": [],
        "Livingston": [],
        "Maplewood": [],
        "Millburn": ["Short Hills"],
        "Montclair": ["Upper Montclair"],
        "Newark": [],
        "North Caldwell": [],
        "Nutley": [],
        "Roseland": [],
        "South Orange Village": ["South Orange", "SOMA"],
        "Verona": [],
        "West Caldwell": [],
        "West Orange": [],
    },
    "Hudson": {
        "Bayonne": [],
        "East Newark": [],
        "Guttenberg": [],
        "Harrison": [],
        "Hoboken": [],
        "Jersey City": [],
        "Kearny": [],
        "North Bergen": [],
        "Secaucus": [],
        "Union City": [],
        "Weehawken": [],
        "West New York": [],
    },
    "Middlesex": {
        "Carteret": [],
        "Cranbury": [],
        "Dunellen": [],
        "East Brunswick": [],
        "Edison": [],
        "Helmetta": [],
        "Highland Park": [],
        "Jamesburg": [],
        "Metuchen": [],
        "Middlesex Borough": ["Middlesex boro"],
        "Milltown": [],
        "Monroe": ["Monroe Township"],
        "New Brunswick": [],
        "North Brunswick": [],
        "Old Bridge": [],
        "Perth Amboy": [],
        "Piscataway": [],
        "Plainsboro": [],
        "Sayreville": ["Parlin"],
        "South Amboy": [],
        "South Brunswick": ["Kendall Park", "Monmouth Junction"],
        "South Plainfield": [],
        "South River": [],
        "Spotswood": [],
        "Woodbridge": ["Iselin", "Colonia", "Avenel", "Fords", "Sewaren", "Port Reading", "Hopelawn"],
    },
    "Union": {
        "Berkeley Heights": [],
        "Clark": [],
        "Cranford": [],
        "Elizabeth": [],
        "Fanwood": [],
        "Garwood": [],
        "Hillside": [],
        "Kenilworth": [],
        "Linden": [],
        "Mountainside": [],
        "New Providence": [],
        "Plainfield": [],
        "Rahway": [],
        "Roselle": [],
        "Roselle Park": [],
        "Scotch Plains": [],
        "Springfield": [],
        "Summit": [],
        "Union Township": ["Union", "Union twp", "Vauxhall"],
        "Westfield": [],
        "Winfield": ["Winfield Park"],
    },
}
MUNICIPALITY_ALIASES: dict[str, list[str]] = {
    m: a for towns in MUNICIPALITIES_BY_COUNTY.values() for m, a in towns.items()}
MUNICIPALITY_COUNTY: dict[str, str] = {
    m: c for c, towns in MUNICIPALITIES_BY_COUNTY.items() for m in towns}

# Town names that are also ordinary English words or first names: the rule-based matcher only
# takes them when capitalised in the question ("Summit", not "summit").
CAPITALISED_ONLY = {"Union", "Summit", "Clark", "Harrison", "Monroe", "Fords", "Linden", "Springfield",
                    "Roselle", "Union twp"}

# Places people name that are not in the covered counties. Used to recognise
# out-of-scope questions quickly ("population of Paterson").
OTHER_NJ_PLACES = [
    "Paterson", "Clifton", "Passaic", "Wayne", "Hackensack", "Teaneck", "Fort Lee", "Englewood",
    "Ridgewood", "Paramus", "Lyndhurst", "Rutherford", "Lodi", "Garfield", "Morristown", "Parsippany",
    "Madison", "Chatham", "Princeton", "Trenton", "Camden", "Toms River", "Atlantic City", "Asbury Park",
    "Red Bank", "Freehold", "Somerville", "Bridgewater", "Bound Brook", "Hamilton", "Cherry Hill",
    "Vineland", "Lakewood", "Long Branch", "Morris County", "Bergen County", "Passaic County",
    "Somerset County", "Monmouth County", "Mercer County", "Ocean County", "Camden County",
    "Burlington County", "Atlantic County", "Hunterdon County", "Sussex County", "Warren County",
    "Gloucester County", "Cumberland County", "Salem County", "Cape May County", "Bergen", "Morris",
]

DEFAULT_MODEL = os.environ.get("ESSEX_AGENT_MODEL", "claude-opus-5-5")
