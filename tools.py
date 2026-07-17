"""
tools.py
---------
Defines the three tools available to the research agent:
1. web_search  -> Tavily API for real-time information
2. calculator  -> safe arithmetic evaluation using numexpr
3. wikipedia   -> factual lookups via the Wikipedia API

Each tool is wrapped with LangChain's @tool decorator, which turns a plain
Python function into something the LLM can "see" and call. The docstring
of each function becomes the tool description the LLM uses to decide
when to call it -- so keep docstrings clear and specific.
"""

import os
import numexpr
import wikipedia
from langchain_core.tools import tool
from tavily import TavilyClient


# ---------------------------------------------------------------------------
# Tool 1: Web Search (Tavily)
# ---------------------------------------------------------------------------
@tool
def web_search(query: str) -> str:
    """
    Search the web for current, real-world information such as recent events,
    statistics, prices, or facts not likely to be common knowledge.
    Use this when the question needs up-to-date or specific real-world data.

    Args:
        query: The search query string.

    Returns:
        A short text summary of the top search results.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY is not set."

    client = TavilyClient(api_key=api_key)
    try:
        response = client.search(query=query, max_results=3)
        results = response.get("results", [])
        if not results:
            return f"No web results found for '{query}'."

        formatted = []
        for r in results:
            title = r.get("title", "")
            content = r.get("content", "")
            formatted.append(f"- {title}: {content}")
        return "\n".join(formatted)
    except Exception as e:
        return f"Web search failed: {e}"


# ---------------------------------------------------------------------------
# Tool 2: Calculator (safe arithmetic via numexpr)
# ---------------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the numeric result.
    Use this for any arithmetic: addition, subtraction, multiplication,
    division, exponents, etc. Do NOT try to do math yourself -- always
    use this tool for calculations to avoid mistakes.

    Args:
        expression: A mathematical expression as a string, e.g. "2100000 / 1000".

    Returns:
        The numeric result as a string, or an error message.
    """
    try:
        # numexpr.evaluate is much safer than Python's built-in eval()
        # because it only understands numeric expressions, not arbitrary code.
        result = numexpr.evaluate(expression)
        return str(result.item() if hasattr(result, "item") else result)
    except Exception as e:
        return f"Calculator error: could not evaluate '{expression}' ({e})"


# ---------------------------------------------------------------------------
# Tool 3: Wikipedia Lookup
# ---------------------------------------------------------------------------
@tool
def wikipedia_lookup(query: str) -> str:
    """
    Look up a factual summary of a topic, person, place, or concept on Wikipedia.
    Use this for general knowledge questions, definitions, historical facts,
    or background information on well-established topics.

    Args:
        query: The topic to look up, e.g. "capital of France".

    Returns:
        A short summary from the relevant Wikipedia article.
    """
    try:
        # search first to resolve ambiguous queries to the best matching title
        search_results = wikipedia.search(query, results=1)
        if not search_results:
            return f"No Wikipedia article found for '{query}'."

        title = search_results[0]
        summary = wikipedia.summary(title, sentences=3, auto_suggest=False)
        return f"[{title}] {summary}"
    except wikipedia.exceptions.DisambiguationError as e:
        options = ", ".join(e.options[:5])
        return f"'{query}' is ambiguous. Did you mean one of: {options}?"
    except Exception as e:
        return f"Wikipedia lookup failed: {e}"


# List of all tools, imported by agent.py
ALL_TOOLS = [web_search, calculator, wikipedia_lookup]
