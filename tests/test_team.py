from research_team.team import MAX_DRAFTS, MAX_QUESTIONS, build_team
from tests.fakes import FakeModel


def role_model(reviews, plan="1. Who built it?\n2. When was it popular?"):
    """The researchers work at the same time, so the answer depends on the prompt and not on the order."""
    def reply(messages):
        text = messages[0].text
        if text.startswith("Split"):
            return plan
        if text.startswith("Answer the question"):
            return "Note about " + text.split("Text: ")[1]
        if text.startswith("Write"):
            return "Better draft" if "Change this" in text else "First draft"
        return reviews.pop(0)
    return FakeModel(answers=[reply] * 30, seen=[])


def prompts(model, start):
    return [m[0].text for m in model.seen if m[0].text.startswith(start)]


def test_good_draft_is_accepted_at_once():
    model = role_model(["OK."])
    state = build_team(model, str.upper).invoke({"topic": "Bikes"})
    assert state["questions"] == ["Who built it?", "When was it popular?"]
    assert state["draft"] == "First draft" and state["drafts"] == 1
    assert "WHO BUILT IT?" in prompts(model, "Write")[0] and "WHEN WAS IT POPULAR?" in prompts(model, "Write")[0]


def test_plan_keeps_numbers_in_questions_and_drops_repeated_ones():
    plan = "1. 19th century bikes?\n2) 1960s bikes?\n\n- Who built them?\n* Who built them?"
    state = build_team(role_model(["OK"], plan), str.upper).invoke({"topic": "Bikes"})
    assert state["questions"] == ["19th century bikes?", "1960s bikes?", "Who built them?"]


def test_critic_sends_the_draft_back():
    model = role_model(["Add a year", "OK"])
    state = build_team(model, str.upper).invoke({"topic": "Bikes"})
    assert state["draft"] == "Better draft" and state["feedback"] == ""
    assert "First draft" in prompts(model, "Write")[1] and "Add a year" in prompts(model, "Write")[1]


def test_team_stops_if_the_critic_is_never_satisfied():
    state = build_team(role_model(["No"] * 9), str.upper).invoke({"topic": "Bikes"})
    assert state["drafts"] == MAX_DRAFTS and state["feedback"] == "No"


def test_failed_search_and_too_many_questions():
    def search(question):
        raise TimeoutError
    state = build_team(role_model(["OK"], plan="\n".join("abcdef")), search).invoke({"topic": "Bikes"})
    assert len(state["notes"]) == MAX_QUESTIONS and all("TimeoutError" in note for note in state["notes"])
