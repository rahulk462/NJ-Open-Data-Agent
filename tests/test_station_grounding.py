"""A question that names a station must be answered around that station, not the town it is in."""
from essex_agent.agent.core import Agent, AgentConfig, ground_station
from essex_agent.agent.rules import parse_radius, plan_rules


class TownCenterLLM:
    """Mimics the planner bug: drops "PATH station" and sends just the town name."""
    calls = 0

    def complete_json(self, system, user, schema=None, max_tokens=300):
        if max_tokens == 20:
            return {"category": "spatial"}
        return {"action": "answer", "tool": "population_near",
                "args": {"location": "Harrison", "radius_mi": 0.5, "group": "all"}, "message": ""}


def test_harrison_path_uses_station_not_town_center():
    q = "What is the population that live 1/2 miles from Harrison PATH station?"
    a = Agent(AgentConfig(backend="gemini", retrieval=False), backend=TownCenterLLM()).ask(q)
    assert a.action == "answer"
    assert "Harrison PATH station" in a.text and "center of Harrison" not in a.text
    assert a.args["location"] == "Harrison (PATH)"


def test_ground_station_leaves_other_plans_alone():
    assert ground_station("people within a mile of Harrison", "population_near", {"location": "Harrison"})[1] == ""
    assert ground_station("How walkable is Newark compared with Harrison PATH station?", "walkability",
                          {"place": "Newark"})[1] == ""
    args, note = ground_station("near the Grove Street PATH stop", "population_near", {"location": "Grove Street"})
    assert args["location"] == "Grove Street (PATH)" and note


def test_fraction_radius():
    assert parse_radius("1/2 miles") == 0.5
    assert parse_radius("1 1/2 miles") == 1.5
    assert parse_radius("3/4 of a mile") == 0.75
    plan = plan_rules("What is the population that live 1/2 miles from Harrison PATH station?")
    assert plan["args"] == {"location": "Harrison (PATH)", "radius_mi": 0.5, "group": "all"}
