"""Append-only audit log. Every tool call, the governance decision, and the
result summary are recorded — the compliance record for a regulated workflow.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "audit.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        actor: str,
        tool: str,
        tool_input: dict[str, Any],
        decision: str,            # "allow" | "deny" | "approved" | "rejected"
        reason: str = "",
        result_summary: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "actor": actor,
            "tool": tool,
            "tool_input": tool_input,
            "decision": decision,
            "reason": reason,
            "result_summary": result_summary or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
