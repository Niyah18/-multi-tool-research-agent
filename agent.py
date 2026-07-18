"""
agent.py
---------
Builds the ReAct-style multi-tool research agent using LangGraph.

Architecture (this is the part to draw as a diagram in your interview):

        START
          |
          v
     [agent node] <---------------
          |                       |
    (LLM decides: answer          |
     directly, or call a tool)    |
          |                       |
   -------+-------                |
   |             |                |
 no tool      tool call           |
 needed          |                |
   |             v                |
   |      [tools node]------------
   |      (executes the tool,
   |       appends result to
   |       the message history)
   |
   v
  END

Key idea: the agent node and tools node form a LOOP. Each time a tool
is called, its result is added to the conversation, and control goes
BACK to the agent node so it can decide the next step. This continues
until the LLM produces a final answer with no further tool calls.
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import ALL_TOOLS

load_dotenv()

MAX_ITERATIONS = 8  # safeguard against infinite tool-calling loops

SYSTEM_PROMPT = """You are a careful research assistant with access to tools:
web_search (real-time info), calculator (arithmetic), and wikipedia_lookup
(general knowledge). Break multi-step questions into smaller steps, call
the right tool for each step, and only give a final answer once you have
enough information. Show your reasoning briefly before each tool call.

When your final answer involves a calculation, format it clearly using
Markdown so it's easy to read:
- Start with a one-line summary of what you're solving for, e.g.
  "To find the length of the train:"
- Use a numbered list (1. 2. 3. ...) for each step, not bold "Step 1:" labels.
- Put any formula or computation on its own standalone line wrapped in
  double dollar signs, like:
  $$60 \\times \\frac{1000}{3600} = 16.67$$
  For a short inline number within a sentence, use single dollar signs,
  like "the speed is $16.67$ m/s".
- CRITICAL: never use \\( \\) or \\[ \\] as math delimiters -- only $ and $$.
- On the very last line, put ONLY the final answer in this exact format
  (nothing else on that line): ANSWER: <the final answer, e.g. 150 meters>
Keep the same numbered-step clarity for any non-math multi-step answers too."""


# ---------------------------------------------------------------------------
# 1. Define the graph's state
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # `add_messages` is a LangGraph reducer: instead of overwriting the
    # message list on every update, it appends new messages to it.
    messages: Annotated[list[AnyMessage], add_messages]


# ---------------------------------------------------------------------------
# 2. Set up the LLM with tools bound to it
# ---------------------------------------------------------------------------
def build_llm():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Copy .env.example to .env and fill it in."
        )
    # openai/gpt-oss-20b: a current Groq-hosted model with solid tool-calling
    # support and a generous free tier. If this model ever gets deprecated,
    # check https://console.groq.com/docs/models for the current list.
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    return llm.bind_tools(ALL_TOOLS)


# ---------------------------------------------------------------------------
# 3. Define the agent node: the LLM reasons and decides what to do next
# ---------------------------------------------------------------------------
def agent_node(state: AgentState, llm) -> dict:
    messages = state["messages"]

    # Prepend the system prompt only once, if not already present
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm.invoke(messages)
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# 4. Define the routing logic: does the agent want to call a tool, or is it done?
# ---------------------------------------------------------------------------
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]

    # Iteration safeguard: count how many AI messages have requested tool calls
    tool_call_count = sum(
        1 for m in state["messages"]
        if getattr(m, "tool_calls", None)
    )
    if tool_call_count >= MAX_ITERATIONS:
        return "end"

    if getattr(last_message, "tool_calls", None):
        return "continue"
    return "end"


# ---------------------------------------------------------------------------
# 5. Assemble the graph
# ---------------------------------------------------------------------------
def build_agent():
    llm = build_llm()
    tool_node = ToolNode(ALL_TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda state: agent_node(state, llm))
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": END},
    )
    graph.add_edge("tools", "agent")  # after a tool runs, go back to the agent

    return graph.compile()


if __name__ == "__main__":
    app = build_agent()

    print("Multi-Tool Research Agent (type 'quit' to exit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        result = app.invoke({"messages": [("user", user_input)]})

        # Print the full reasoning trace -- useful to show in a demo
        print("\n--- Reasoning trace ---")
        for m in result["messages"]:
            role = m.__class__.__name__
            content = getattr(m, "content", "")
            tool_calls = getattr(m, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    print(f"[{role}] -> calling tool: {tc['name']}({tc['args']})")
            elif content:
                print(f"[{role}] {content}")
        print("-----------------------\n")

        final_answer = result["messages"][-1].content
        print(f"Agent: {final_answer}\n")
