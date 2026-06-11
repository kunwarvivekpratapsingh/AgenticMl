"""Dataset semantics the feature engine needs to know: which column is the
entity key, the event timestamp, and the (optional) target label, plus domain
hints. Provided upfront via a JSON config where known; gaps are filled at
runtime by the `ask_user` tool.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# fields the agent must resolve before time-based feature discovery; target is
# optional (its absence simply switches discovery into unsupervised mode).
_REQUIRED = {"entity_key": True, "timestamp": True, "target": False}


@dataclass
class DatasetSpec:
    entity_key: str | None = None
    timestamp: str | None = None
    target: str | None = None
    domain_hints: dict[str, Any] = field(default_factory=dict)
    allowed_windows: tuple[str, ...] = ("24h", "7d", "30d", "all")

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetSpec":
        d = json.loads(Path(path).read_text())
        return cls(
            entity_key=d.get("entity_key"),
            timestamp=d.get("timestamp"),
            target=d.get("target"),
            domain_hints=d.get("domain_hints", {}),
            allowed_windows=tuple(d.get("allowed_windows", ("24h", "7d", "30d", "all"))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_key": self.entity_key,
            "timestamp": self.timestamp,
            "target": self.target,
            "domain_hints": self.domain_hints,
            "allowed_windows": list(self.allowed_windows),
        }

    def digest(self) -> str:
        """Stable hash for lineage — records which semantics produced a feature."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def gaps(self, columns: list[str]) -> list[dict[str, Any]]:
        """Fields still unresolved (None) or pointing at a missing column. Drives
        the agent's `ask_user` calls before it proposes features."""
        cols = set(columns)
        out = []
        for f, required in _REQUIRED.items():
            val = getattr(self, f)
            if val is None or val not in cols:
                out.append({"field": f, "required": required, "current": val})
        return out

    def set_field(self, field_name: str, value: str) -> None:
        if field_name not in _REQUIRED:
            raise ValueError(f"unknown dataset field: {field_name}")
        setattr(self, field_name, value)
