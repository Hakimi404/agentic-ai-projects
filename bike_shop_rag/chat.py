"""Ask the bike shop. Every answer names its sources.

python -m bike_shop_rag.chat
"""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from bike_shop_rag.search import Index, load_chunks

REWRITE = """Rewrite the last question so that it can be understood without the chat.
Do not answer it. Reply with the question only.

Chat:
{chat}

Last question: {question}"""
ANSWER = """You answer questions for a bike shop. Use only the numbered paragraphs.
Put the number of the paragraph behind every fact, like [1].
If the paragraphs do not contain the answer, say that you do not know and do not guess.

{context}"""


class ShopChat:
    def __init__(self, model, index=None):
        self.model, self.index, self.history = model, index or Index(load_chunks()), []

    def ask(self, question):
        """Returns the answer and the chunks that it really cites."""
        search_for = self._standalone(question)
        chunks = self.index.search(search_for)
        context = "\n\n".join("[{0}] {1}\n{2}".format(i, c.name, c.text) for i, c in enumerate(chunks, 1))
        answer = self.model.invoke(
            [SystemMessage(ANSWER.format(context=context)), *self.history[-6:], HumanMessage(question)]).text
        self.history += [HumanMessage(question), AIMessage(answer)]
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
        return answer, [chunks[n - 1] for n in cited if 1 <= n <= len(chunks)]

    def _standalone(self, question):
        """"And for two days?" finds nothing on its own, so the chat has to be added."""
        if not self.history:
            return question
        chat = "\n".join("{0}: {1}".format(m.type, m.text) for m in self.history[-6:])
        return self.model.invoke(REWRITE.format(chat=chat, question=question)).text


def main():
    from model import get_model

    chat = ShopChat(get_model())
    print("Empty line to stop.")
    while question := input("You: ").strip():
        answer, sources = chat.ask(question)
        print("Shop: {0}\n      Sources: {1}".format(answer, ", ".join(c.name for c in sources) or "none"))


if __name__ == "__main__":
    main()
