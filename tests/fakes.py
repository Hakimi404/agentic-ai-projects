"""A model that gives prepared answers, so the tests need no key and no internet."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeModel(BaseChatModel):
    answers: list          # texts, messages, or functions that get the messages
    seen: list = []        # everything the model was asked

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer(messages)
        if isinstance(answer, str):
            answer = AIMessage(answer)
        return ChatResult(generations=[ChatGeneration(message=answer)])


def tool_call(name, id="1", **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])
