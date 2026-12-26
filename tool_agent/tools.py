"""Tools for the agent. The free services need no key."""

import ast
import operator
import time

import requests
from langchain_core.tools import tool

HEADERS = {"User-Agent": "agentic-ai-projects/1.0 (learning project)"}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
             ast.USub: operator.neg, ast.UAdd: operator.pos}
WEATHER = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy", 45: "fog", 48: "fog",
           51: "drizzle", 53: "drizzle", 55: "drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
           71: "light snow", 73: "snow", 75: "heavy snow", 80: "showers", 81: "showers", 82: "heavy showers",
           95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}


def calculate(expression):
    """Only numbers and the operators above. eval() would run any code the model writes."""
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("power too large")    # 9**9**9 would never finish
            return OPERATORS[type(node.op)](left, right)
        raise ValueError("only numbers and + - * / // % ** are allowed")

    return value(ast.parse(expression.strip(), mode="eval").body)


def fetch(url, **params):
    """Try up to three times, but only when waiting can help: no connection, too many requests, server trouble."""
    for wait in (1, 3, None):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=15)
            if wait is None or (response.status_code != 429 and response.status_code < 500):
                break
        except (requests.ConnectionError, requests.Timeout):
            if wait is None:
                raise
        time.sleep(wait)
    response.raise_for_status()
    return response.json()


@tool
def calculator(expression: str) -> str:
    """Calculate exactly, e.g. "(12.5 + 3) * 4". Use it for every calculation."""
    return str(calculate(expression))


@tool
def weather(city: str) -> str:
    """Current weather and today's highest and lowest temperature in a city."""
    places = fetch("https://geocoding-api.open-meteo.com/v1/search", name=city, count=1).get("results")
    if not places:
        return "No place called {0} found. Ask the user which city they mean.".format(city)
    place = places[0]
    data = fetch("https://api.open-meteo.com/v1/forecast", latitude=place["latitude"], longitude=place["longitude"],
                 current="temperature_2m,weather_code", daily="temperature_2m_max,temperature_2m_min",
                 timezone="auto", forecast_days=1)
    return "{0}, {1}: {2} °C, {3}. Today {4} to {5} °C.".format(
        place["name"], place.get("country", "?"), data["current"]["temperature_2m"],
        WEATHER.get(data["current"]["weather_code"], "unknown"),
        data["daily"]["temperature_2m_min"][0], data["daily"]["temperature_2m_max"][0])


@tool
def wikipedia(topic: str) -> str:
    """The introduction of the best matching English Wikipedia article."""
    pages = fetch("https://en.wikipedia.org/w/api.php", action="query", format="json", generator="search",
                  gsrsearch=topic, gsrlimit=1, prop="extracts", exintro=1, explaintext=1).get("query", {}).get("pages")
    if not pages:
        return "No article found."
    page = next(iter(pages.values()))
    return "{0}: {1}".format(page["title"], page.get("extract", "")[:1500])


TOOLS = [calculator, weather, wikipedia]
