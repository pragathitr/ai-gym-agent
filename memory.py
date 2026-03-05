"""
memory.py — Persistent session history for Chris.

Stores workout rep counts across sessions in a JSON file.
Each session is a date-stamped dict of {workout_name: reps}.
"""
import json
import os
from datetime import date

HISTORY_FILE = "workout_history.json"


def _load() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r") as f:
        return json.load(f)


def _save(history: list):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def save_session(session: dict):
    """Append today's session to history. session = {"Squats": 15, ...}"""
    if not session:
        return
    history = _load()
    history.append({"date": str(date.today()), "workouts": session})
    _save(history)


def get_history() -> list:
    """Return full history list, newest first."""
    return list(reversed(_load()))


def get_totals() -> dict:
    """Return lifetime total reps per workout across all sessions."""
    totals = {}
    for entry in _load():
        for name, reps in entry.get("workouts", {}).items():
            totals[name] = totals.get(name, 0) + reps
    return totals


def get_last_session() -> dict:
    """Return the most recent session dict, or {} if none."""
    history = _load()
    return history[-1] if history else {}


def get_streak() -> int:
    """Consecutive days with at least one workout (including today)."""
    history = _load()
    if not history:
        return 0
    dates = sorted({entry["date"] for entry in history}, reverse=True)
    streak = 0
    prev = date.today()
    for d_str in dates:
        d = date.fromisoformat(d_str)
        if (prev - d).days > 1:
            break
        streak += 1
        prev = d
    return streak
