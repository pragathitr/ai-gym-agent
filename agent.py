"""
agent.py — LangGraph + Gemini coaching brain for Chris.

Handles open-ended voice queries during or between workouts:
  "How am I doing?"
  "What should I work on today?"
  "My knees hurt, what should I skip?"
  "How many squats have I done this week?"

Usage:
    from agent import ask_coach
    response = ask_coach("How am I doing today?", session, history)
    # response is a string — pass to speak()
"""
import os
from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class CoachState(TypedDict):
    question: str
    session:  dict   # current session reps  e.g. {"Squats": 10}
    history:  list   # from memory.get_history()
    answer:   str


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def _get_llm():
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not set. "
            "Get a free key at https://aistudio.google.com and set it:\n"
            "  $env:GOOGLE_API_KEY='your-key'  (PowerShell)\n"
            "  set GOOGLE_API_KEY=your-key      (cmd)"
        )
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.7,
    )


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def _build_context(state: CoachState) -> str:
    lines = ["You are Chris, a motivating personal gym trainer. Be concise (1-3 sentences). No markdown."]

    if state["session"]:
        lines.append("Today's session so far:")
        for name, reps in state["session"].items():
            lines.append(f"  - {name}: {reps} reps")
    else:
        lines.append("No workouts done yet in this session.")

    recent = state["history"][:7]  # last 7 sessions
    if recent:
        lines.append("Recent workout history (newest first):")
        for entry in recent:
            workouts = ", ".join(f"{k}: {v}" for k, v in entry.get("workouts", {}).items())
            lines.append(f"  {entry['date']}: {workouts}")
    else:
        lines.append("No previous workout history.")

    return "\n".join(lines)


def _coach_node(state: CoachState) -> CoachState:
    try:
        llm     = _get_llm()
        context = _build_context(state)
        msgs    = [
            SystemMessage(content=context),
            HumanMessage(content=state["question"]),
        ]
        response = llm.invoke(msgs)
        state["answer"] = response.content.strip()
    except EnvironmentError as e:
        state["answer"] = str(e).split("\n")[0]  # just the first line
    except Exception as e:
        state["answer"] = "Sorry, I couldn't reach my coaching brain right now."
        print(f"[AGENT] Error: {e}")
    return state


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

_graph = StateGraph(CoachState)
_graph.add_node("coach", _coach_node)
_graph.set_entry_point("coach")
_graph.add_edge("coach", END)
_app = _graph.compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ask_coach(question: str, session: dict = None, history: list = None) -> str:
    """
    Ask the Gemini coaching agent a question.
    Returns a spoken-friendly string answer.
    """
    result = _app.invoke({
        "question": question,
        "session":  session  or {},
        "history":  history  or [],
        "answer":   "",
    })
    return result["answer"]
