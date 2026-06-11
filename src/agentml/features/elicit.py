"""Elicitation — how the agent asks the user for required details.

Mirrors the Governor's injected `approval_fn` pattern: an `ask_fn` callback is
injected into the agent context. Default is an interactive CLI prompt; tests and
non-interactive runs inject `auto_ask` with canned answers.
"""

from __future__ import annotations

from typing import Any, Callable

# (question, payload) -> answer. payload carries {"field", "options", "context"}.
AskFn = Callable[[str, dict[str, Any]], str]


def cli_ask(question: str, payload: dict[str, Any]) -> str:
    """Default interactive elicitation — prompt the user on the terminal."""
    print("\n" + "-" * 60)
    print(f"INPUT NEEDED: {question}")
    if payload.get("context"):
        print(f"context: {payload['context']}")
    if payload.get("options"):
        print(f"options: {payload['options']}")
    return input("> ").strip()


def auto_ask(answers: dict[str, str]) -> AskFn:
    """Non-interactive elicitation for tests / automation. Looks answers up by
    the payload's `field` first, then by the literal question text."""
    def _ask(question: str, payload: dict[str, Any]) -> str:
        key = payload.get("field")
        if key and key in answers:
            return answers[key]
        return answers.get(question, "")
    return _ask
