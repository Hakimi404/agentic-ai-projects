"""Four roles write a short report: a planner, researchers side by side, a writer and a critic.

    plan -> research (one per question, at the same time) -> write <-> review -> END

python -m research_team.team "Why did the penny-farthing disappear?"
"""

import re
import sys
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

MAX_QUESTIONS, MAX_DRAFTS = 4, 3
PLAN = "Split this topic into 2 to {limit} short questions that can be answered with Wikipedia. One per line, nothing else.\n{topic}"
NOTES = "Answer the question in at most three sentences, only with this text. Say so if the text does not help.\nQuestion: {question}\nText: {text}"
WRITE = "Write a report of at most 200 words about: {topic}\nUse only these notes:\n{notes}\n{feedback}"
REVIEW = ("Check the report against the notes. Is every statement supported, and is the topic covered?\n"
          "Answer with OK or with a short list of what must change.\nTopic: {topic}\nNotes:\n{notes}\nReport:\n{draft}")


class State(TypedDict, total=False):
    topic: str
    questions: list[str]
    notes: Annotated[list[str], add]    # the researchers write at the same time, so their notes are joined
    draft: str
    drafts: int
    feedback: str


def build_team(model, search):
    """`search` turns a question into a text. It is a parameter so that tests need no internet."""
    def ask(prompt, **values):
        return model.invoke(prompt.format(**values)).text.strip()

    def plan(state):
        # Only the number of the list goes away: "1. 19th century bikes" must not become "th century bikes"
        lines = [re.sub(r"^\s*([-*]|\d+[.)])\s+", "", line).strip()
                 for line in ask(PLAN, topic=state["topic"], limit=MAX_QUESTIONS).splitlines()]
        questions = list(dict.fromkeys(line for line in lines if line))    # each question only once
        return {"questions": questions[:MAX_QUESTIONS] or [state["topic"]], "drafts": 0}

    def send_researchers(state):
        return [Send("research", {"question": question}) for question in state["questions"]]

    def research(task):
        try:
            text = search(task["question"])
        except Exception as error:      # one failed search must not stop the others
            return {"notes": ["{0}: nothing found ({1})".format(task["question"], type(error).__name__)]}
        return {"notes": ["{0}: {1}".format(task["question"], ask(NOTES, question=task["question"], text=text))]}

    def write(state):
        feedback = "Your last draft:\n{0}\nChange this:\n{1}".format(state["draft"], state["feedback"]) if state.get("feedback") else ""
        draft = ask(WRITE, topic=state["topic"], notes="\n".join(state["notes"]), feedback=feedback)
        return {"draft": draft, "drafts": state["drafts"] + 1}

    def review(state):
        verdict = ask(REVIEW, topic=state["topic"], notes="\n".join(state["notes"]), draft=state["draft"])
        return {"feedback": "" if verdict.upper().rstrip(".!") == "OK" else verdict}

    def next_step(state):
        """The limit matters: a writer and a critic can disagree forever."""
        return "write" if state["feedback"] and state["drafts"] < MAX_DRAFTS else END

    graph = StateGraph(State)
    for node in (plan, research, write, review):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", send_researchers, ["research"])
    graph.add_edge("research", "write")
    graph.add_edge("write", "review")
    graph.add_conditional_edges("review", next_step, ["write", END])
    return graph.compile()


def main():
    from model import get_model
    from tool_agent.tools import wikipedia

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    team = build_team(get_model(), lambda question: wikipedia.invoke({"topic": question}))
    state = team.invoke({"topic": " ".join(sys.argv[1:])})
    print("{0}\n\n({1} questions, {2} drafts)".format(state["draft"], len(state["questions"]), state["drafts"]))
    if state["feedback"]:
        print("The critic was not satisfied:", state["feedback"])


if __name__ == "__main__":
    main()
