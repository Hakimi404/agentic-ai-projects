"""A support desk as a LangGraph workflow. The model sorts, normal code decides the way.

    classify -> billing / technical / general -> END
             -> human (stops and waits for a person) -> END

python -m support_router.graph "I was charged twice!"
"""

import sys
from typing import Annotated, Literal, TypedDict
from operator import add

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

MINIMUM = 0.7
SORT = """Sort a message to a software company. Answer with JSON only:
{"category": "billing" or "technical" or "general", "confidence": 0 to 1, "angry": true or false}
Use a low confidence if the message fits several categories or none."""
ROLES = {
    "billing": "You help with invoices. Never promise a refund, only say that the team will check it.",
    "technical": "You help with technical problems. Give at most three clear steps.",
    "general": "You answer general questions briefly and friendly.",
}


class Sorted(BaseModel):
    category: Literal["billing", "technical", "general"]
    confidence: float = Field(ge=0, le=1)
    angry: bool


class State(TypedDict, total=False):
    message: str
    category: str
    confidence: float
    angry: bool
    answer: str
    steps: Annotated[list[str], add]    # every node adds its name, nothing is overwritten


def route(state):
    """Unsure or angry: a person takes over. This rule is code, so it can be read and tested."""
    if state["confidence"] < MINIMUM or state["angry"]:
        return "human"
    return state["category"]


def build_graph(model, checkpointer=None):
    def classify(state):
        text = model.invoke([SystemMessage(SORT), HumanMessage(state["message"])]).text
        try:
            result = Sorted.model_validate_json(text[text.index("{"):text.rindex("}") + 1])
        except (ValueError, ValidationError):
            # An answer nobody can read counts as "not sure"
            result = Sorted(category="general", confidence=0, angry=False)
        return {**result.model_dump(), "steps": ["classify"]}

    def handler(name):
        def answer(state):
            reply = model.invoke([SystemMessage(ROLES[name]), HumanMessage(state["message"])]).text
            return {"answer": reply, "steps": [name]}
        return answer

    def human(state):
        reply = ""
        while not reply.strip():    # Enter pressed by accident must not send an empty answer to the customer
            reply = interrupt({"message": state["message"], "category": state["category"], "angry": state["angry"]})
        return {"answer": reply, "steps": ["human"]}

    graph = StateGraph(State)
    graph.add_node("classify", classify)
    graph.add_node("human", human)
    for name in ROLES:
        graph.add_node(name, handler(name))
        graph.add_edge(name, END)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route, [*ROLES, "human"])
    graph.add_edge("human", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())    # needed to wait for a person


def main():
    from model import get_model

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    app, config = build_graph(get_model()), {"configurable": {"thread_id": "1"}}
    state = app.invoke({"message": " ".join(sys.argv[1:])}, config)
    while "__interrupt__" in state:
        print("A person is needed:", state["__interrupt__"][0].value)
        state = app.invoke(Command(resume=input("Your answer: ")), config)
    print("{0}\n\nWay: {1} (confidence {2})".format(state["answer"], " -> ".join(state["steps"]), state["confidence"]))


if __name__ == "__main__":
    main()
