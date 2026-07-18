"""
streamlit_app.py
------------------
A simple web UI for the Multi-Tool Research Agent, built with Streamlit.

Run with:
    streamlit run streamlit_app.py

This gives you:
- A chat-style interface (type a question, see the answer)
- A visible, expandable "reasoning trace" under each answer showing
  exactly which tools the agent called, with what arguments, and what
  they returned -- this is the part worth showing off in an interview.
"""

import os
import re

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# On Streamlit Community Cloud, API keys are set via the app's "Secrets"
# panel (st.secrets) rather than a local .env file. Bridge them into
# environment variables here so agent.py / tools.py (which read from
# os.environ) work unchanged both locally and when deployed.
for key in ("GROQ_API_KEY", "TAVILY_API_KEY"):
    if key in st.secrets and key not in os.environ:
        os.environ[key] = st.secrets[key]

from agent import build_agent


def fix_latex_delimiters(text: str) -> str:
    """
    Some LLMs output LaTeX using \\( \\) and \\[ \\] delimiters, which
    Streamlit's markdown renderer does NOT understand -- it only renders
    $...$ (inline) and $$...$$ (block). This converts the former to the
    latter so math always displays correctly regardless of what the model
    produced.
    """
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.DOTALL)
    return text


def split_answer_line(text: str):
    """
    The system prompt asks the model to end calculation answers with a
    line like 'ANSWER: 150 meters'. Pull that out so it can be rendered
    in its own highlighted box, separate from the step-by-step reasoning.
    Returns (body_text, answer_text_or_None).
    """
    match = re.search(r"^ANSWER:\s*(.+)$", text, flags=re.MULTILINE)
    if not match:
        return text, None
    answer = match.group(1).strip()
    body = text[: match.start()].rstrip()
    return body, answer

st.set_page_config(
    page_title="Multi-Tool Research Agent",
    page_icon="🔎",
    layout="centered",
)

st.title("🔎 Multi-Tool Research Agent")
st.caption(
    "Ask a question. The agent will decide, step by step, whether it needs "
    "**web search**, **Wikipedia**, or a **calculator** to answer it."
)

# ---------------------------------------------------------------------------
# Set up the agent once and cache it across reruns (Streamlit reruns the
# whole script on every interaction, so this avoids rebuilding the graph
# and reconnecting to the LLM every single time).
# ---------------------------------------------------------------------------
@st.cache_resource
def get_agent():
    return build_agent()

try:
    agent_app = get_agent()
except RuntimeError as e:
    st.error(f"Setup error: {e}")
    st.stop()

# ---------------------------------------------------------------------------
# Keep chat history in Streamlit's session state so it persists across
# reruns within the same browser session.
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role": ..., "content": ..., "trace": [...]}

# Render past messages
for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        body, answer = split_answer_line(fix_latex_delimiters(turn["content"]))
        st.markdown(body)
        if answer:
            st.success(f"**Answer:** {answer}")
        if turn.get("trace"):
            with st.expander("Show agent reasoning trace"):
                for step in turn["trace"]:
                    st.markdown(step)

# ---------------------------------------------------------------------------
# Handle new input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Ask something, e.g. 'What is 45678 * 23?'")

if user_input:
    # Show the user's message immediately
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and calling tools..."):
            result = agent_app.invoke({"messages": [HumanMessage(content=user_input)]})

        # Build a readable reasoning trace from the message history
        trace_lines = []
        for m in result["messages"]:
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                    trace_lines.append(f"🛠️ **Called `{tc['name']}`** with `{args}`")
            elif isinstance(m, ToolMessage):
                content = m.content if len(m.content) < 400 else m.content[:400] + "..."
                trace_lines.append(f"↩️ **Tool result:** {content}")

        final_answer = result["messages"][-1].content
        body, answer = split_answer_line(fix_latex_delimiters(final_answer))
        st.markdown(body)
        if answer:
            st.success(f"**Answer:** {answer}")

        if trace_lines:
            with st.expander("Show agent reasoning trace"):
                for line in trace_lines:
                    st.markdown(line)

    st.session_state.history.append(
        {"role": "assistant", "content": final_answer, "trace": trace_lines}
    )

# ---------------------------------------------------------------------------
# Sidebar: quick info + reset button, useful for demos
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Available tools")
    st.markdown(
        "- **web_search** — real-time info (Tavily)\n"
        "- **wikipedia_lookup** — general knowledge\n"
        "- **calculator** — arithmetic (numexpr)"
    )
    st.divider()
    st.markdown(
        "**Try asking:**\n"
        "- *What's the population of the capital of France, divided by 1000?*\n"
        "- *Who invented the telephone?*\n"
        "- *What is 45678 \\* 23?*"
    )
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
