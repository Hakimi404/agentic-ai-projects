"""An agent loop written by hand: the model picks a tool, sees the result, and goes on.

python -m tool_agent.agent "How many degrees warmer is Cairo than Oslo right now?"
"""

import sys

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tool_agent.tools import TOOLS

SYSTEM = SystemMessage(
    "Answer with the help of your tools. Never calculate in your head and never guess current facts. "
    "If a tool fails, try once more with other words or say what is missing.")


def run_agent(model, question, tools=TOOLS, max_steps=8, on_step=lambda name, args, result: None):
    by_name = {tool.name: tool for tool in tools}
    model = model.bind_tools(tools)
    messages = [SYSTEM, HumanMessage(question)]
    for _ in range(max_steps):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.text
        for call in reply.tool_calls:
            # A failed tool must not stop the agent: the model reads the error and can react
            try:
                result = by_name[call["name"]].invoke(call["args"])
            except KeyError:
                result = "Error: there is no tool called {0}".format(call["name"])
            except Exception as error:
                result = "Error: {0}".format(error)
            on_step(call["name"], call["args"], result)
            messages.append(ToolMessage(str(result), tool_call_id=call["id"]))
    raise RuntimeError("No answer after {0} steps".format(max_steps))


if __name__ == "__main__":
    from model import get_model

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(run_agent(get_model(), " ".join(sys.argv[1:]),
                    on_step=lambda name, args, result: print("  {0}{1} -> {2}".format(name, args, str(result)[:100]))))
