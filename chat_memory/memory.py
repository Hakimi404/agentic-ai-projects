"""Five ways for a chatbot to remember. Each one decides which messages the model sees."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


class NoMemory:
    """Forgets everything after each answer."""

    def messages(self):
        return []

    def add(self, question, answer):
        pass


class FullMemory(NoMemory):
    """Keeps everything. Nothing is lost, but the prompt gets longer and longer."""

    def __init__(self):
        self.history = []

    def messages(self):
        return list(self.history)

    def add(self, question, answer):
        self.history += [HumanMessage(question), AIMessage(answer)]


class WindowMemory(FullMemory):
    """Keeps only the last few turns."""

    def __init__(self, turns=3):
        super().__init__()
        self.turns = turns

    def messages(self):
        return self.history[-2 * self.turns:]


class BudgetMemory(FullMemory):
    """Keeps as many of the last turns as fit into a number of characters. The price of a prompt has a limit."""

    def __init__(self, characters=2000):
        super().__init__()
        self.characters = characters

    def messages(self):
        start, used = len(self.history), 0
        while start:
            used += sum(len(m.text) for m in self.history[start - 2:start])
            if used > self.characters:
                break
            start -= 2
        return self.history[start:]


class SummaryMemory(FullMemory):
    """Keeps the last few turns and lets the model shorten everything older."""

    def __init__(self, model, turns=2):
        super().__init__()
        self.model, self.turns, self.summary = model, turns, ""

    def messages(self):
        start = [SystemMessage("Earlier in this chat: " + self.summary)] if self.summary else []
        return start + self.history

    def add(self, question, answer):
        super().add(question, answer)
        old, self.history = self.history[:-2 * self.turns], self.history[-2 * self.turns:]
        if old:
            lines = "\n".join("{0}: {1}".format(m.type, m.content) for m in old)
            self.summary = self.model.invoke(
                "Update the summary of a chat. Keep names, numbers and wishes. At most 80 words.\n"
                "Summary so far: {0}\nNew lines:\n{1}".format(self.summary or "none", lines)).text
