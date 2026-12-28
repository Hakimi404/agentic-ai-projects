import pytest
from langgraph.types import Command

from support_router.graph import build_graph, route
from tests.fakes import FakeModel

CONFIG = {"configurable": {"thread_id": "test"}}


@pytest.mark.parametrize("category, confidence, angry, expected", [
    ("billing", 0.9, False, "billing"), ("technical", 0.7, False, "technical"),
    ("general", 0.69, False, "human"), ("billing", 1.0, True, "human"),
])
def test_route(category, confidence, angry, expected):
    assert route({"category": category, "confidence": confidence, "angry": angry}) == expected


@pytest.mark.parametrize("category", ["billing", "technical", "general"])
def test_every_way_through_the_graph(category):
    sort = '```json\n{"category": "%s", "confidence": 0.95, "angry": false}\n```' % category
    model = FakeModel(answers=[sort, "Here is your answer"], seen=[])
    state = build_graph(model).invoke({"message": "Hello"}, CONFIG)
    assert state["steps"] == ["classify", category] and state["answer"] == "Here is your answer"


@pytest.mark.parametrize("sort", ['{"category": "billing", "confidence": 0.9, "angry": true}', "no idea",
                                  '{"category": "sales", "confidence": 1, "angry": false}'])
def test_graph_waits_for_a_person(sort):
    app = build_graph(FakeModel(answers=[sort], seen=[]))
    state = app.invoke({"message": "This is the third time!"}, CONFIG)
    assert "answer" not in state and state["__interrupt__"][0].value["message"] == "This is the third time!"
    state = app.invoke(Command(resume="  "), CONFIG)
    assert "answer" not in state and "__interrupt__" in state
    state = app.invoke(Command(resume="I am sorry, I will call you."), CONFIG)
    assert state["answer"] == "I am sorry, I will call you." and state["steps"] == ["classify", "human"]
