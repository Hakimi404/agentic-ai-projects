import pytest
import requests

from tests.fakes import FakeModel, tool_call
from tool_agent import tools
from tool_agent.agent import run_agent
from tool_agent.tools import calculate


def test_calculate():
    assert calculate("(12.5 + 3) * 4") == 62
    assert calculate("-2 ** 2") == -4
    assert calculate("17 // 5 + 17 % 5") == 5


@pytest.mark.parametrize("bad", ["__import__('os').getcwd()", "9**9**9", "'a' * 3", "True + 1", "x + 1"])
def test_calculate_refuses_everything_else(bad):
    with pytest.raises(ValueError):
        calculate(bad)


def test_agent_uses_the_result_of_a_tool():
    model = FakeModel(answers=[tool_call("calculator", expression="6 * 7"),
                               lambda messages: "It is " + messages[-1].content], seen=[])
    assert run_agent(model, "What is 6 times 7?") == "It is 42"


def test_agent_survives_errors_and_unknown_tools():
    steps = []
    model = FakeModel(answers=[tool_call("calculator", expression="1 / 0"), tool_call("email", to="me"), "Sorry"], seen=[])
    assert run_agent(model, "?", on_step=lambda *step: steps.append(step[2])) == "Sorry"
    assert steps[0].startswith("Error: division") and "no tool called email" in steps[1]


def test_missing_data_inside_a_tool_is_not_reported_as_a_missing_tool(monkeypatch):
    monkeypatch.setattr(tools, "fetch", lambda url, **params: {"results": [{"name": "Oslo"}]})
    steps = []
    model = FakeModel(answers=[tool_call("weather", city="Oslo"), "Sorry"], seen=[])
    run_agent(model, "?", on_step=lambda *step: steps.append(step[2]))
    assert steps == ["Error: 'latitude'"]


def test_same_question_goes_to_a_service_only_once(monkeypatch):
    asked = []

    def fetch(url, **params):
        asked.append(params["name"])
        if len(asked) == 1:
            raise requests.ConnectionError
        return {}
    monkeypatch.setattr(tools, "fetch", fetch)
    model = FakeModel(answers=[tool_call("weather", city="Oslo") for _ in range(3)] + ["Done"], seen=[])
    assert run_agent(model, "?") == "Done"
    assert asked == ["Oslo", "Oslo"]    # again after the error, but not after the answer


def test_agent_stops_after_max_steps():
    model = FakeModel(answers=[tool_call("calculator", expression="1") for _ in range(3)], seen=[])
    with pytest.raises(RuntimeError):
        run_agent(model, "?", max_steps=3)


def test_weather(monkeypatch):
    def fetch(url, **params):
        if "geocoding" in url:
            return {"results": [{"name": "Oslo", "country": "Norway", "latitude": 59.9, "longitude": 10.7}]}
        return {"current": {"temperature_2m": -3, "weather_code": 71},
                "daily": {"temperature_2m_min": [-6], "temperature_2m_max": [-1]}}
    monkeypatch.setattr(tools, "fetch", fetch)
    assert tools.weather.invoke({"city": "Oslo"}) == "Oslo, Norway: -3 °C, light snow. Today -6 to -1 °C."
    monkeypatch.setattr(tools, "fetch", lambda url, **params: {})
    assert "No place" in tools.weather.invoke({"city": "Xyz"})


def answers(monkeypatch, *codes):
    """Let the internet answer with these status codes. Returns the waiting times."""
    left, waits = list(codes), []

    def get(url, **options):
        code = left.pop(0)
        if code is None:
            raise requests.ConnectionError("offline")
        response = requests.Response()
        response.status_code, response._content = code, b'{"ok": true}'
        return response
    monkeypatch.setattr(tools.requests, "get", get)
    monkeypatch.setattr(tools.time, "sleep", waits.append)
    return waits


def test_fetch_tries_again_when_the_service_is_busy(monkeypatch):
    waits = answers(monkeypatch, None, 503, 200)
    assert tools.fetch("https://example.com") == {"ok": True} and waits == [1, 3]


@pytest.mark.parametrize("codes, tries", [((404,), 1), ((500, 500, 500), 3), ((None, None, None), 3)])
def test_fetch_gives_up(monkeypatch, codes, tries):
    waits = answers(monkeypatch, *codes)
    with pytest.raises(requests.RequestException):
        tools.fetch("https://example.com")
    assert len(waits) == tries - 1
