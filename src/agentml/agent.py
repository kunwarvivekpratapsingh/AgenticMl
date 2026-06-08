"""The planner-executor loop.

A manual agentic loop over /v1/messages (NOT the SDK auto tool-runner) so that
every tool call passes through the Governor before it executes. Prompt caching
is applied to the frozen system prompt + tool schemas; only the growing
conversation is sent at full price each turn.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic

from .config import Settings
from .governance import Governor
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, AgentContext, ToolExecutor


def _result_block(tool_use_id: str, payload: dict[str, Any], is_error: bool = False) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": json.dumps(payload, default=str),
        "is_error": is_error,
    }


def run_agent(goal: str, ctx: AgentContext, governor: Governor,
              settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or Settings()
    client = anthropic.Anthropic()
    executor = ToolExecutor(ctx)

    # tools render at position 0; cache_control on the last system block caches
    # tools + system together. System prompt is frozen -> stable cache prefix.
    system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]

    for turn in range(settings.max_turns):
        resp = client.messages.create(
            model=settings.model,
            max_tokens=settings.max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": settings.effort},
            tools=TOOLS,
            messages=messages,
        )

        # surface narration
        for block in resp.content:
            if block.type == "text" and block.text.strip():
                print(f"\n[agent] {block.text.strip()}")

        if resp.stop_reason == "end_turn":
            messages.append({"role": "assistant", "content": resp.content})
            break

        if resp.stop_reason != "tool_use":
            messages.append({"role": "assistant", "content": resp.content})
            continue

        # preserve full content (incl. thinking blocks + tool_use) for continuation
        messages.append({"role": "assistant", "content": resp.content})

        tool_results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            name, tool_input = block.name, block.input

            decision = governor.authorize(name, tool_input, ctx.state)
            if not decision.allowed:
                ctx.audit.record(actor=governor.role, tool=name, tool_input=tool_input,
                                 decision="deny", reason=decision.reason)
                print(f"[governance] DENIED {name}: {decision.reason}")
                tool_results.append(_result_block(
                    block.id, {"error": decision.reason, "denied": True}, is_error=True))
                continue

            try:
                result = executor.dispatch(name, tool_input)
                ctx.audit.record(actor=governor.role, tool=name, tool_input=tool_input,
                                 decision="allow", reason=decision.reason,
                                 result_summary={k: result[k] for k in list(result)[:6]})
                print(f"[tool] {name} ✓")
                tool_results.append(_result_block(block.id, result))
            except Exception as e:  # surface to the model so it can adapt
                ctx.audit.record(actor=governor.role, tool=name, tool_input=tool_input,
                                 decision="error", reason=str(e))
                print(f"[tool] {name} ERROR: {e}")
                tool_results.append(_result_block(block.id, {"error": str(e)}, is_error=True))

        messages.append({"role": "user", "content": tool_results})
    else:
        print(f"\n[agent] hit max_turns ({settings.max_turns}); stopping.")

    return {"state": ctx.state, "turns": turn + 1, "messages": messages}
