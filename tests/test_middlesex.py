"""Middlesex County open GIS data: RIDE shuttle and community facilities."""
import pytest

from essex_agent.agent.core import Agent, AgentConfig
from essex_agent.data import store
from essex_agent.geo import distance_to_lines_miles, haversine_miles
from essex_agent.tools import ToolError, run_tool


def test_ride_snapshot():
    s = store.ride_stops()
    assert s["route"].value_counts().to_dict() == {"M7": 10, "M1": 8}
    assert (s["county"] == "Middlesex").all() and (s["weekday_stops"] > 0).all()
    assert {f["properties"]["route"] for f in store.ride_routes()["features"]} == {"M1", "M7"}


def test_distance_to_lines_matches_haversine():
    line = [[-74.40, 40.45], [-74.30, 40.45]]
    d = distance_to_lines_miles([40.46, 40.45, 40.45], [-74.35, -74.25, -74.35], [line])
    assert d[0] == pytest.approx(float(haversine_miles(40.46, -74.35, 40.45, -74.35)), rel=0.005)
    assert d[1] == pytest.approx(float(haversine_miles(40.45, -74.25, 40.45, -74.30)), rel=0.005)
    assert d[2] == pytest.approx(0.0, abs=1e-9)


def test_ride_stops_in_town_and_elsewhere():
    assert run_tool("ride_shuttle", {"place": "Sayreville"}).value == 4
    r = run_tool("ride_shuttle", {"place": "Edison"})
    assert r.value == 0 and "nearest" in r.text
    assert run_tool("ride_shuttle", {"place": "Newark"}).value == 0
    assert run_tool("ride_shuttle", {"route": "m-7"}).value == 10
    with pytest.raises(ToolError):
        run_tool("ride_shuttle", {"route": "M3"})


def test_ride_reach():
    both = run_tool("ride_shuttle", {"radius_mi": 0.75}).value
    m1 = run_tool("ride_shuttle", {"radius_mi": 0.75, "route": "M1"}).value
    m7 = run_tool("ride_shuttle", {"radius_mi": 0.75, "route": "M7"}).value
    assert max(m1, m7) < both <= m1 + m7
    seniors = run_tool("ride_shuttle", {"radius_mi": 0.75, "group": "seniors"}).value
    assert 0 < seniors < both
    pct = run_tool("ride_shuttle", {"radius_mi": 0.5, "route": "M7", "place": "Old Bridge", "stat": "percent"})
    assert 0 < pct.value < 100 and pct.unit == "%"


def test_facilities():
    assert run_tool("middlesex_facilities", {"kind": "library", "place": "Edison"}).value == 3
    assert run_tool("middlesex_facilities", {"kind": "food pantries"}).value == len(
        store.facilities().query("kind == 'food_pantry'"))
    near = run_tool("middlesex_facilities", {"kind": "supermarket", "location": "New Brunswick station"})
    assert isinstance(near.value, str) and near.value in near.text
    pct = run_tool("middlesex_facilities", {"kind": "supermarket", "place": "Perth Amboy", "radius_mi": 0.5})
    assert 0 < pct.value < 100
    with pytest.raises(ToolError, match="outside the covered area"):
        run_tool("middlesex_facilities", {"kind": "library", "place": "Newark"})
    with pytest.raises(ToolError, match="outside the covered area"):
        run_tool("middlesex_facilities", {"kind": "library", "location": "Newark Penn Station"})


@pytest.mark.parametrize("q, tool, action", [
    ("What RIDE shuttle stops are in Sayreville?", "ride_shuttle", "answer"),
    ("How many seniors live within 3/4 mile of the M1 shuttle route?", "ride_shuttle", "answer"),
    ("How many people live near the shuttle?", None, "clarify"),
    ("How many county parks are in Highland Park?", "middlesex_facilities", "answer"),
    ("What is the population of Highland Park?", "acs_lookup", "answer"),
    ("How many libraries are in Newark?", "middlesex_facilities", "refuse"),
])
def test_rules_route_middlesex_questions(q, tool, action):
    a = Agent(AgentConfig()).ask(q)
    assert a.action == action and a.tool == tool
