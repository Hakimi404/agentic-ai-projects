"""Chat in the terminal and see how much the model has to read.

python -m chat_memory.chat --memory window
"""

import argparse

from langchain_core.messages import HumanMessage, SystemMessage

from chat_memory.memory import BudgetMemory, FullMemory, NoMemory, SummaryMemory, WindowMemory

SYSTEM = SystemMessage("You are a friendly assistant. Keep your answers short.")


class Chatbot:
    def __init__(self, model, memory):
        self.model, self.memory, self.characters = model, memory, 0

    def ask(self, question):
        messages = [SYSTEM, *self.memory.messages(), HumanMessage(question)]
        self.characters = sum(len(m.text) for m in messages)
        answer = self.model.invoke(messages).text
        self.memory.add(question, answer)
        return answer


def main():
    from model import get_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", choices=["none", "full", "window", "budget", "summary"], default="full")
    choice = parser.parse_args().memory
    model = get_model()
    memory = {"none": NoMemory, "full": FullMemory, "window": WindowMemory, "budget": BudgetMemory,
              "summary": lambda: SummaryMemory(model)}[choice]()
    bot = Chatbot(model, memory)
    print("Empty line to stop.")
    while question := input("You: ").strip():
        print("Bot: {0}\n     ({1} characters sent)".format(bot.ask(question), bot.characters))


if __name__ == "__main__":
    main()
