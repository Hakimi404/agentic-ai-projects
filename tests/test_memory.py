from chat_memory.chat import Chatbot
from chat_memory.memory import BudgetMemory, FullMemory, NoMemory, SummaryMemory, WindowMemory
from tests.fakes import FakeModel


def talk(memory, turns=5):
    model = FakeModel(answers=["answer {0}".format(i) for i in range(turns)], seen=[])
    bot = Chatbot(model, memory)
    for i in range(turns):
        bot.ask("question {0}".format(i))
    return [m.text for m in model.seen[-1]]


def test_no_memory_sees_only_the_question():
    assert talk(NoMemory())[1:] == ["question 4"]


def test_full_memory_sees_everything():
    assert talk(FullMemory())[1:4] == ["question 0", "answer 0", "question 1"]


def test_window_memory_forgets_old_turns():
    assert talk(WindowMemory(turns=1))[1:] == ["question 3", "answer 3", "question 4"]


def test_budget_memory_keeps_whole_turns_that_fit():
    # One turn "question 3" + "answer 3" has 18 characters
    assert talk(BudgetMemory(characters=40))[1:] == ["question 2", "answer 2", "question 3", "answer 3", "question 4"]
    assert talk(BudgetMemory(characters=17))[1:] == ["question 4"]


def test_summary_memory_shortens_old_turns():
    writer = FakeModel(answers=["User is called Mia", "User is called Mia, likes tea"], seen=[])
    memory = SummaryMemory(writer, turns=1)
    memory.add("I am Mia", "Hi Mia")
    assert memory.summary == ""                    # nothing is old yet
    memory.add("I like tea", "Nice")
    memory.add("Bye", "Bye")
    assert "User is called Mia" in writer.seen[1][0].text   # the old summary is passed on
    assert memory.messages()[0].text.endswith("User is called Mia, likes tea")
    assert len(memory.messages()) == 3
