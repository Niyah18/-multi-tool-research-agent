# Multi-Tool Research Agent

A ReAct-style AI agent built with **LangGraph** that answers multi-step
questions by reasoning about what information it needs and calling the
right tool at each step.

## Tools
| Tool | Purpose |
|---|---|
| `web_search` | Real-time information via the Tavily API |
| `calculator` | Safe arithmetic evaluation via `numexpr` |
| `wikipedia_lookup` | General knowledge / factual lookups via Wikipedia |

## Architecture

The agent is a loop between two nodes in a LangGraph `StateGraph`:

```
START -> agent -> (needs a tool?) -> tools -> agent -> ... -> END
```

- **agent node**: the LLM (Groq-hosted `openai/gpt-oss-20b`, free tier) looks at the conversation so far and
  decides whether it has enough information to answer, or needs to call a tool.
- **tools node**: executes whichever tool the LLM requested and appends the
  result back into the conversation.
- The loop repeats until the LLM answers with no further tool calls, or a
  max-iteration safeguard (8 tool calls) is hit to prevent infinite loops.

This explicit graph structure (rather than a black-box `AgentExecutor`) makes
the reasoning loop visible and easy to explain / extend.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# then fill in your GROQ_API_KEY and TAVILY_API_KEY in .env
```

## Run (command line)

```bash
python agent.py
```

## Run (web UI)

```bash
streamlit run streamlit_app.py
```

This opens a chat-style web interface in your browser at `http://localhost:8501`.
Type a question, and the answer appears with an expandable **"Show agent
reasoning trace"** section underneath showing exactly which tools were
called, with what arguments, and what they returned. This is the version
worth demoing live in an interview.

This starts an interactive CLI. Try a multi-hop question, e.g.:

> What is the population of the capital of France, divided by 1000?

The agent will print its full reasoning trace (which tools it called and
why) before giving the final answer -- useful for demoing in an interview.

## Example reasoning trace

```
[HumanMessage] What is the population of the capital of France, divided by 1000?
[AIMessage] -> calling tool: wikipedia_lookup({'query': 'capital of France'})
[ToolMessage] [Paris] Paris is the capital and most populous city of France...
[AIMessage] -> calling tool: web_search({'query': 'Paris population 2026'})
[ToolMessage] - Paris population: approximately 2.1 million (city proper)...
[AIMessage] -> calling tool: calculator({'expression': '2100000 / 1000'})
[ToolMessage] 2100.0
[AIMessage] The population of Paris, divided by 1000, is approximately 2100.
```

## Possible extensions
- Add a reflection step where the agent critiques its own answer before finalizing
- Add persistent memory across multiple user turns
- Add more tools (e.g. a code execution sandbox, a weather API)
- Wrap in a Streamlit UI to show the reasoning trace live
