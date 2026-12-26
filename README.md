# Agentic AI projects

Six small projects with LangChain and LangGraph, from a simple chain to a team of agents. They practise the topics of Codecademy's path *Agentic AI Mastery*. The code and the example documents are written from scratch and do not contain the course's files.

[![Tests](https://github.com/Hakimi404/agentic-ai-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/Hakimi404/agentic-ai-projects/actions/workflows/tests.yml)

| Project | What it shows | Run it |
|---|---|---|
| [Postcard chain](postcard_chain) | Three prompts in a row, each uses the results before it | `python -m postcard_chain.chain "Lisbon"` |
| [Chat memory](chat_memory) | Five kinds of memory: none, full, window, budget, summary | `python -m chat_memory.chat --memory window` |
| [Tool agent](tool_agent) | An agent loop with a calculator, weather and Wikipedia | `python -m tool_agent.agent "How much warmer is Cairo than Oslo?"` |
| [Bike shop RAG](bike_shop_rag) | Search in documents, answers with sources, follow-up questions | `python -m bike_shop_rag.chat` |
| [Support router](support_router) | A graph that sorts messages and waits for a person if it is unsure | `python -m support_router.graph "I was charged twice!"` |
| [Research team](research_team) | Planner, parallel researchers, writer and critic | `python -m research_team.team "Why did the penny-farthing disappear?"` |

## Setup

Python 3.12:

```
pip install -r requirements.txt
pytest
```

The tests and the search comparison below need no key. For everything else, set `GOOGLE_API_KEY` (Gemini). To use another model, set `LLM_MODEL`, for example `openai:gpt-4o-mini`, and install its LangChain package.

## Which search is best?

`python -m bike_shop_rag.evaluate` asks 20 questions about 15 paragraphs and counts how often the right paragraph is found:

| Search | First place | Top 3 | Mean reciprocal rank |
|---|---|---|---|
| Keyword (BM25) | 15 of 20 | 17 of 20 | 0.79 |
| Vector (three-letter pieces) | 15 of 20 | 17 of 20 | 0.82 |
| Hybrid (both rankings together) | **17 of 20** | 17 of 20 | 0.87 |

The mean reciprocal rank also counts lower places: second place gives half a point, third place a third.

Twenty questions are few, so a difference of two can be chance. All three searches compare letters and words, not meaning. That is why the hybrid search misses questions such as "Is financing possible?", where the document says "monthly instalments". A trained embedding model should help there.

## Decisions

- **Calculator without `eval`:** the model writes the expression, so `eval` would run any code. The calculator only accepts numbers and arithmetic, and it refuses huge powers.
- **Errors go to the model:** a failed tool does not stop the agent. The model reads the error and can try something else.
- **Busy services get a second chance:** weather and Wikipedia are asked up to three times, but not after an error that waiting cannot fix.
- **Every loop has a limit:** the agent stops after 8 steps and the research team after 3 drafts.
- **The way is decided by code:** in the support router the model only sorts the message. Whether a person takes over is a normal `if` that can be tested.

## What was tested

The tests use a fake model with prepared answers. They check the program around the model, not how good real answers are. The conversations have not been tried with a real model yet. Weather and Wikipedia were tried once with the real services.
