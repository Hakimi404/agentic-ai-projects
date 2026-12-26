"""The one place that decides which language model is used.

    GOOGLE_API_KEY  key for Gemini (the default)
    LLM_MODEL       another model as "provider:name". Its package must be installed.
"""

import os

DEFAULT = "google_genai:gemini-flash-latest"


def get_model(temperature=0):
    from langchain.chat_models import init_chat_model

    name = os.environ.get("LLM_MODEL", DEFAULT)
    if name.startswith("google_genai:") and not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("Please set GOOGLE_API_KEY first (see README).")
    return init_chat_model(name, temperature=temperature)
