# Agentic AI projects

"Agent" sounds bigger than it is. Most of the time it is a loop, a few tools and some rules for when to stop. These six small projects show that step by step, from a simple chain to a team of agents, with LangChain and LangGraph.

They go with the path *Agentic AI Mastery* on Codecademy. The code and the example documents are written from scratch, and none of the course's files are in here.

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

The tests and the two comparisons below need no key. For everything else, set `GOOGLE_API_KEY` (Gemini). To use another model, set `LLM_MODEL`, for example `openai:gpt-4o-mini`, and install its LangChain package.

## What does memory cost?

A language model remembers nothing. The program has to send the old messages again with every question, and every character is paid for. `python -m chat_memory.compare` counts how much a model would have to read in a chat with 30 questions of 100 characters and answers of 400 characters:

| Memory | Requests | Characters read | Last prompt | Turns still known word by word |
|---|---|---|---|---|
| None | 30 | 4,620 | 154 | 0 |
| Window (last 3 turns) | 30 | 46,620 | 1,654 | 3 |
| Budget (2,000 characters) | 30 | 59,620 | 2,154 | 4 |
| Summary | 58 | 76,998 | 1,656 | 2 |
| Full | 30 | 222,120 | 14,654 | 30 |

The summary looks like the clever choice, but someone has to write it, and that is a second request after almost every question. Up to 8 questions it costs more than simply keeping everything. These are characters and not real tokens, and the summary is assumed to be 480 characters long.

## Which search is best?

`python -m bike_shop_rag.evaluate` asks 20 questions about 15 paragraphs and counts how often the right paragraph is found:

| Search | First place | Top 3 | Mean reciprocal rank |
|---|---|---|---|
| Keyword (BM25) | 15 of 20 | 17 of 20 | 0.79 |
| Vector (three-letter pieces) | 15 of 20 | 17 of 20 | 0.82 |
| Vector without repetition (MMR) | 15 of 20 | 17 of 20 | 0.82 |
| Hybrid (both rankings together) | **17 of 20** | 17 of 20 | 0.87 |

The mean reciprocal rank also counts lower places: second place gives half a point, third place a third.

Twenty questions are few, so a difference of two can be chance. Avoiding repetition changes nothing here, because the documents of the shop hardly repeat themselves.

All of these searches compare letters and words, not meaning. "Is financing possible?" finds nothing useful, because the document says "monthly instalments". A trained embedding model should help there.

## Decisions

- **No `eval` in the calculator.** The model writes the expression, and `eval` would run any code in it. This calculator only knows numbers and arithmetic, and it refuses huge powers.
- **A failed tool is not the end.** The model reads the error and can try something else. Weather and Wikipedia are asked up to three times if they are busy, but never twice for the same thing once they have answered.
- **Every loop has a limit.** The agent stops after 8 steps and the research team after 3 drafts. A writer and a critic can disagree forever.
- **A person takes over when it matters.** The model only sorts the support messages. Whether a person has to answer is a normal `if`, so it can be read and tested.

## What was tested

The tests use a fake model with prepared answers. They show that the program around the model works, not that real answers are good: the conversations have not been tried with a real model yet. Weather and Wikipedia were tried once with the real services.
