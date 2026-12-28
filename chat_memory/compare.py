"""What does each kind of memory cost in a long chat? Needs no language model.

python -m chat_memory.compare --turns 30
"""

import argparse

from langchain_core.messages import AIMessage, HumanMessage

from chat_memory.chat import Chatbot
from chat_memory.memory import BudgetMemory, FullMemory, NoMemory, SummaryMemory, WindowMemory

QUESTION, ANSWER, SUMMARY = "q" * 100, "a" * 400, "s" * 480    # 80 words are about 480 characters


class CountingModel:
    """Stands in for the model. It only counts what a real one would have to read."""

    def __init__(self):
        self.requests, self.characters = 0, 0

    def invoke(self, prompt):
        is_summary = isinstance(prompt, str)
        self.requests += 1
        self.characters += len(prompt) if is_summary else sum(len(m.text) for m in prompt)
        return AIMessage(SUMMARY if is_summary else ANSWER)


def measure(name, turns):
    model = CountingModel()
    memory = {"none": NoMemory, "full": FullMemory, "window": WindowMemory, "budget": BudgetMemory,
              "summary": lambda: SummaryMemory(model)}[name]()
    bot = Chatbot(model, memory)
    for _ in range(turns):
        bot.ask(QUESTION)
    remembered = sum(isinstance(m, HumanMessage) for m in memory.messages())
    return {"requests": model.requests, "read": model.characters, "last": bot.characters, "remembered": remembered}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", type=int, default=30)
    turns = parser.parse_args().turns
    print("{0:8} {1:>9} {2:>16} {3:>12} {4:>17}".format("memory", "requests", "characters read", "last prompt", "turns word by word"))
    for name in ("none", "full", "window", "budget", "summary"):
        print("{0:8} {requests:9} {read:16,} {last:12,} {remembered:17}".format(name, **measure(name, turns)))


if __name__ == "__main__":
    main()
