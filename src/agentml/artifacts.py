"""Artifact store — the pipeline's shared state.

Tool outputs can be large (a SHAP matrix, a full profile, a fitted model). We do
NOT push those into Claude's context. Each tool writes the full object here and
returns a compact summary + an artifact_id. Claude can re-read detail later via
the `query_artifact` tool.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib


@dataclass
class Artifact:
    artifact_id: str
    kind: str                 # e.g. "dataset_profile", "feature_set", "model"
    summary: dict[str, Any]   # small, JSON-safe — safe to show the model
    path: Path                # where the full object is persisted


class ArtifactStore:
    """Filesystem-backed, per-run. Big objects via joblib; summaries via JSON."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir / "artifacts"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, Artifact] = {}

    def put(self, kind: str, obj: Any, summary: dict[str, Any]) -> str:
        artifact_id = f"{kind}_{uuid.uuid4().hex[:8]}"
        path = self.dir / f"{artifact_id}.joblib"
        joblib.dump(obj, path)
        (self.dir / f"{artifact_id}.summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        self._index[artifact_id] = Artifact(artifact_id, kind, summary, path)
        return artifact_id

    def get(self, artifact_id: str) -> Any:
        art = self._index.get(artifact_id)
        if art is None:
            raise KeyError(f"unknown artifact_id: {artifact_id}")
        return joblib.load(art.path)

    def summary(self, artifact_id: str) -> dict[str, Any]:
        art = self._index.get(artifact_id)
        if art is None:
            raise KeyError(f"unknown artifact_id: {artifact_id}")
        return art.summary

    def list_ids(self) -> list[dict[str, str]]:
        return [{"artifact_id": a.artifact_id, "kind": a.kind} for a in self._index.values()]
