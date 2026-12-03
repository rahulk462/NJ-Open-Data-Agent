"""Tests against the committed data snapshot in data/processed."""
import math

import pytest

from essex_agent import places
from essex_agent.agent.core import Agent, AgentConfig
from essex_agent.tools import ToolError, run_tool
from essex_agent.data import store


def test_snapshot_totals():
    # 2020 census: Essex County had 863,728 residents; blocks must sum to that.
    assert int(store.blocks()["pop"].sum()) == 863728
    assert int(store.decennial()["pop_2020"].sum()) == 863728
    assert len(store.acs("municipality")) == 22


def test_percent_moe_is_positive():
    r = run_tool("acs_lookup", {"place": "Newark", "measure": "poverty", "stat": "percent"})
    assert 0 < r.value < 100 and r.moe > 0


def test_topcoded_income_has_no_value():
    r = run_tool("acs_lookup", {"place": "Millburn", "measure": "median_household_income"})
    assert r.value is None and "top-code" in r.text


def test_outside_county_and_ambiguous():
    with pytest.raises(ToolError, match="not in Essex"):
        run_tool("acs_lookup", {"place": "Hoboken", "measure": "population"})
    with pytest.raises(ToolError, match="ambiguous"):
        run_tool("acs_lookup", {"place": "Orange", "measure": "population"})


def test_station_resolution():
    assert places.resolve_station("Newark Penn Station").municipality == "Newark"
    assert places.resolve_station("Mountain Station").name == "Mountain Station"
    assert places.find_station_in_text("near the train station") is None


def test_population_near_grows_with_radius():
    a = run_tool("population_near", {"location": "South Orange", "radius_mi": 0.25}).value
    b = run_tool("population_near", {"location": "South Orange", "radius_mi": 0.5}).value
    assert 0 < a < b


@pytest.mark.parametrize("q,action", [
    ("What is the population of Newark?", "answer"),
    ("How many people live near the train station?", "clarify"),
    ("What is the crime rate in Newark?", "refuse"),
    ("Population of Jersey City?", "refuse"),
])
def test_rule_agent_behaviour(q, action):
    assert Agent(AgentConfig(backend="rules", retrieval=False)).ask(q).action == action
