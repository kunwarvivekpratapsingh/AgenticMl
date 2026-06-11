"""Declarative feature specification.

A `FeatureSpec` is a JSON-serializable description of ONE feature — which
primitive to apply, to which columns, with what params. The agent emits these;
the deterministic `FeatureEngine` executes them. Because a spec is pure data
(no code), a feature is reproducible across runs and identifiable by content
(`fingerprint`), which the feature catalog uses for versioning.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

# Names of the governed primitives (see primitives.py). Kept as a tuple so the
# set of allowed transforms is explicit and inspectable.
PRIMITIVE_NAMES = (
    "passthrough",
    "binary_flag",
    "time_component",
    "expanding_count",
    "expanding_mean_ratio",
    "time_since_last",
    "category_frequency",
    "rolling_window_agg",
    "arithmetic",
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str                                  # output column; unique within a set
    primitive: str                             # one of PRIMITIVE_NAMES
    params: dict[str, Any] = field(default_factory=dict)
    source_columns: tuple[str, ...] = ()       # raw columns the feature reads
    entity: str | None = None                  # group key (e.g. account_id)
    timestamp: str | None = None               # ordering column (past-only semantics)
    window: str | None = None                  # e.g. "24h", "7d"; None = non-windowed
    description: str = ""

    # --- identity / serialization -------------------------------------------
    def _content(self) -> dict[str, Any]:
        """Fields that define the feature's VALUE (excludes name/description)."""
        return {
            "primitive": self.primitive,
            "params": self.params,
            "source_columns": list(self.source_columns),
            "entity": self.entity,
            "timestamp": self.timestamp,
            "window": self.window,
        }

    def fingerprint(self) -> str:
        """Content hash — two specs with the same fingerprint compute the same
        values, so the catalog can treat them as the same feature version."""
        canonical = json.dumps(self._content(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "primitive": self.primitive,
            "params": self.params,
            "source_columns": list(self.source_columns),
            "entity": self.entity,
            "timestamp": self.timestamp,
            "window": self.window,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureSpec":
        return cls(
            name=d["name"],
            primitive=d["primitive"],
            params=dict(d.get("params", {})),
            source_columns=tuple(d.get("source_columns", ())),
            entity=d.get("entity"),
            timestamp=d.get("timestamp"),
            window=d.get("window"),
            description=d.get("description", ""),
        )


def serialize_specs(specs: list[FeatureSpec]) -> str:
    return json.dumps([s.to_dict() for s in specs])


def deserialize_specs(text: str) -> list[FeatureSpec]:
    return [FeatureSpec.from_dict(d) for d in json.loads(text)]
