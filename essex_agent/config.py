"""Constants for the Essex County, NJ scope."""
from __future__ import annotations

import os
from pathlib import Path

STATE_FIPS = "34"
COUNTY_FIPS = "013"
COUNTY_NAME = "Essex County, New Jersey"

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ESSEX_DATA_DIR", REPO_ROOT / "data" / "processed"))
OUTPUT_DIR = Path(os.environ.get("ESSEX_OUTPUT_DIR", REPO_ROOT / "outputs"))

# The 22 municipalities of Essex County. Keys are the short names people use;
# values are extra aliases. The Census names (e.g. "Newark city") are matched
# to these by stripping the legal suffix.
MUNICIPALITY_ALIASES: dict[str, list[str]] = {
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
}

# Places people name that are not municipalities in Essex County. Used to
# recognise out-of-scope questions quickly ("population of Jersey City").
OTHER_NJ_PLACES = [
    "Jersey City", "Hoboken", "Paterson", "Elizabeth", "Edison", "New Brunswick",
    "Trenton", "Camden", "Princeton", "Hackensack", "Clifton", "Passaic",
    "Union City", "Bayonne", "Woodbridge", "Toms River", "Atlantic City",
    "Morristown", "Summit", "Kearny", "Harrison", "Lyndhurst", "Union",
    "Hudson County", "Bergen County", "Middlesex County", "Passaic County",
    "Union County", "Morris County", "Hudson", "Bergen", "Middlesex",
]

DEFAULT_MODEL = os.environ.get("ESSEX_AGENT_MODEL", "claude-opus-5-5")
