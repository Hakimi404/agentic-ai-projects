from postcard_chain.chain import build_chain
from tests.fakes import FakeModel


def test_each_step_gets_the_result_of_the_step_before():
    model = FakeModel(answers=["tram 28", "Hello from the tram!", "Hallo aus der Tram!"], seen=[])
    result = build_chain(model).invoke({"place": "Lisbon", "mood": "funny", "language": "German"})
    assert result["translation"] == "Hallo aus der Tram!"
    prompts = [messages[0].content for messages in model.seen]
    assert "Lisbon" in prompts[0]
    assert "tram 28" in prompts[1] and "funny" in prompts[1]
    assert "Hello from the tram!" in prompts[2] and "German" in prompts[2]
