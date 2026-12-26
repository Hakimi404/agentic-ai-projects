"""Three prompts in a row: facts about a place -> a postcard -> a translation.

python -m postcard_chain.chain "Lisbon" --language German
"""

import argparse

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

FACTS = ChatPromptTemplate.from_template(
    "Name three well-known sights or foods of {place}. One short line each, nothing else.")
POSTCARD = ChatPromptTemplate.from_template(
    "Write a {mood} holiday postcard from {place} to a friend, at most 60 words. Use only these facts:\n{facts}")
TRANSLATE = ChatPromptTemplate.from_template(
    "Translate into {language}. Keep the tone and answer with the translation only:\n{postcard}")


def build_chain(model):
    """Every step adds its result, so later steps can use all earlier ones."""
    def step(prompt):
        return prompt | model | StrOutputParser()

    return (RunnablePassthrough.assign(facts=step(FACTS))
            | RunnablePassthrough.assign(postcard=step(POSTCARD))
            | RunnablePassthrough.assign(translation=step(TRANSLATE)))


def main():
    from model import get_model

    parser = argparse.ArgumentParser()
    parser.add_argument("place")
    parser.add_argument("--mood", default="cheerful")
    parser.add_argument("--language", default="German")
    result = build_chain(get_model(temperature=0.8)).invoke(vars(parser.parse_args()))
    for name in ("facts", "postcard", "translation"):
        print("--- {0} ---\n{1}\n".format(name, result[name]))


if __name__ == "__main__":
    main()
