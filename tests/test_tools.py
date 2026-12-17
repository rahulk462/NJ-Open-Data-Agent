"""Tests against the committed data snapshot in data/processed."""
import math

import pytest

from essex_agent import places
from essex_agent.agent.core import Agent, AgentConfig
from essex_agent.tools import ToolError, run_tool
from essex_agent.data import store


def test_snapshot_totals():
    # 2020 census: Essex 863,728, Hudson 724,854, Middlesex 863,162, Union 575,345; blocks must sum to that.
    want = {"Essex": 863728, "Hudson": 724854, "Middlesex": 863162, "Union": 575345}
    assert store.blocks().groupby("county")["pop"].sum().astype(int).to_dict() == want
    assert store.decennial().groupby("county")["pop_2020"].sum().astype(int).to_dict() == want
    assert store.acs("municipality")["county"].value_counts().to_dict() == {
        "Middlesex": 25, "Essex": 22, "Union": 21, "Hudson": 12}
    assert len(store.acs("county")) == 4


def test_percent_moe_is_positive():
    r = run_tool("acs_lookup", {"place": "Newark", "measure": "poverty", "stat": "percent"})
    assert 0 < r.value < 100 and r.moe > 0


def test_topcoded_income_has_no_value():
    r = run_tool("acs_lookup", {"place": "Millburn", "measure": "median_household_income"})
    assert r.value is None and "top-code" in r.text


def test_outside_county_and_ambiguous():
    with pytest.raises(ToolError, match="outside the covered area"):
        run_tool("acs_lookup", {"place": "Paterson", "measure": "population"})
    with pytest.raises(ToolError, match="ambiguous"):
        run_tool("acs_lookup", {"place": "Orange", "measure": "population"})
    with pytest.raises(ToolError, match="ambiguous"):
        run_tool("acs_lookup", {"place": "the county", "measure": "population"})


def test_new_counties():
    assert run_tool("acs_lookup", {"place": "Hoboken", "measure": "population"}).value > 50000
    assert run_tool("acs_lookup", {"place": "Hudson County", "measure": "population"}).value > 700000
    # Union Township and Union County, Middlesex Borough and Middlesex County are different places.
    assert run_tool("acs_lookup", {"place": "Union", "measure": "population"}).value < 70000
    assert run_tool("acs_lookup", {"place": "Union County", "measure": "population"}).value > 500000
    assert run_tool("acs_lookup", {"place": "Middlesex Borough", "measure": "population"}).value < 20000
    r = run_tool("rank_municipalities", {"measure": "population", "county": "Middlesex", "n": 2})
    assert r.value == ["Edison", "Woodbridge"]
    assert run_tool("rank_municipalities", {"measure": "population"}).value == "Newark"
    assert run_tool("transit_stops", {"place": "Jersey City", "mode": "path"}).value == 4
    with pytest.raises(ToolError, match="outside the covered area"):
        run_tool("population_near", {"lat": 40.92, "lon": -74.17, "radius_mi": 1})  # Paterson


def test_station_resolution():
    assert places.resolve_station("Newark Penn Station").municipality == "Newark"
    assert places.resolve_station("Mountain Station").name == "Mountain Station"
    assert places.find_station_in_text("near the train station") is None
    assert places.resolve_station("Hoboken Terminal").mode == "rail"
    assert places.resolve_station("Hoboken PATH").mode == "path"
    assert places.resolve_station("Journal Square").municipality == "Jersey City"
    assert places.resolve_station("Secaucus Junction").municipality == "Secaucus"


def test_place_text_matching():
    assert places.find_municipalities_in_text("Union County poverty") == []
    assert places.find_counties_in_text("Union County poverty") == ["Union"]
    assert places.find_municipalities_in_text("the labor union in Newark") == ["Newark"]
    assert places.find_municipalities_in_text("seniors in Iselin") == ["Woodbridge"]
    assert places.find_counties_in_text("income in Middlesex") == ["Middlesex"]
    assert places.find_municipalities_in_text("population of North Bergen") == ["North Bergen"]
    assert places.find_other_place_in_text("population of North Bergen") is None


def test_population_near_grows_with_radius():
    a = run_tool("population_near", {"location": "South Orange", "radius_mi": 0.25}).value
    b = run_tool("population_near", {"location": "South Orange", "radius_mi": 0.5}).value
    assert 0 < a < b


@pytest.mark.parametrize("q,action", [
    ("What is the population of Newark?", "answer"),
    ("How many people live near the train station?", "clarify"),
    ("What is the crime rate in Newark?", "refuse"),
    ("Population of Jersey City?", "answer"),
    ("Population of Paterson?", "refuse"),
    ("What is the population of the county?", "clarify"),
    ("Which town in Union County has the highest poverty rate?", "answer"),
])
def test_rule_agent_behaviour(q, action):
    assert Agent(AgentConfig(backend="rules", retrieval=False)).ask(q).action == action


def test_walkability_links_every_block():
    b = store.blocks_walk()
    assert b["walk_index"].notna().all()
    w = store.walkability()
    assert w["walk_index"].between(1, 20).all() and len(w) > 2000


def test_walkability_town_has_car_free_context():
    r = run_tool("walkability", {"place": "Hoboken"})
    assert 15 < r.value <= 20 and "no vehicle" in r.text and "epa_walkability" in r.datasets
    assert "sidewalks" in r.uncertainty  # says what the index does not measure


def test_walkability_station_and_rank():
    r = run_tool("walkability", {"location": "Newark Penn Station", "radius_mi": 0.5})
    assert r.map["radius_mi"] == 0.5 and 1 <= r.value <= 20
    low = run_tool("rank_municipalities", {"measure": "walk_index", "order": "lowest", "n": 3, "county": "Middlesex"})
    assert len(low.value) == 3
    hi = run_tool("rank_municipalities", {"measure": "walk_index", "order": "highest"})
    assert run_tool("walkability", {"place": hi.value}).text.endswith("ranks 1 of 80 towns in the four counties on the index.")


def test_walkability_rules_routing():
    a = Agent(AgentConfig())
    assert a.ask("How walkable is Rahway?").tool == "walkability"
    assert a.ask("How walkable is my neighborhood?").action == "clarify"
    assert a.ask("How walkable is Morristown?").action == "refuse"
    assert a.ask("How many households in Newark have no car?").tool == "acs_lookup"
