"""The agent's LLM steps are generators so a browser can drive them; check both drivers agree."""
from essex_agent.agent.core import Agent, AgentConfig, LLMRequest


class FakeLLM:
    """Classifies as lookup, first plans a bad measure, then repairs it."""
    def __init__(self):
        self.calls = 0

    def complete_json(self, system, user, schema=None, max_tokens=300):
        self.calls += 1
        if max_tokens == 20:
            return {"category": "lookup"}
        if "failed with" in user:
            return {"action": "answer", "tool": "acs_lookup", "args": {"place": "Newark", "measure": "population"},
                    "message": ""}
        return {"action": "answer", "tool": "acs_lookup", "args": {"place": "Newark", "measure": "pop_2020"},
                "message": ""}


def _agent():
    return Agent(AgentConfig(backend="fake", classify=True, retrieval=False), backend=FakeLLM())


def test_sync_ask_repairs_tool_error():
    a = _agent().ask("What is the population of Newark?")
    assert a.action == "answer" and a.llm_calls == 3
    assert "repaired" in a.steps[0]


def test_generator_driver_matches_sync():
    agent, llm = _agent(), FakeLLM()
    gen, reply = agent.ask_steps("What is the population of Newark?"), None
    n = 0
    while True:
        try:
            req = gen.send(reply)
        except StopIteration as s:
            a = s.value
            break
        assert isinstance(req, LLMRequest)
        n += 1
        reply = llm.complete_json(req.system, req.user, req.schema, req.max_tokens)
    b = _agent().ask("What is the population of Newark?")
    assert n == 3 and a.value == b.value and a.text == b.text and a.llm_calls == 3


def test_llm_error_is_reported_not_raised():
    class Broken(FakeLLM):
        def complete_json(self, *a, **k):
            raise ValueError("no JSON")
    a = Agent(AgentConfig(backend="fake", classify=False, retrieval=False), backend=Broken()).ask("population of Newark")
    assert a.action == "error" and "no JSON" in a.text
