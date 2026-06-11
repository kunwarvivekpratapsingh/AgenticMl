"""Durable feature catalog.

This is the piece that makes discovered features REUSABLE by scientists later:
a cross-run store of feature DEFINITIONS (specs) + METADATA (importance, stats,
lineage, owner, version). The per-run ArtifactStore is ephemeral; this is not.

`FeatureStore` is an abstraction (like `DataSource` and the deploy backends) so
it can be swapped for Feast / a Hadoop-backed store later. `LocalFeatureStore`
uses SQLite for the catalog and Parquet for optional materialized snapshots.
Features are versioned by content fingerprint: re-registering an identical spec
is idempotent; changing params bumps the version.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .engine import FeatureEngine
from .spec import FeatureSpec


@dataclass
class FeatureRecord:
    spec: FeatureSpec
    version: int
    fingerprint: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    values_path: str | None = None

    def summary(self) -> dict[str, Any]:
        """Compact, JSON-safe view for the agent / catalog listings."""
        return {
            "name": self.spec.name,
            "version": self.version,
            "primitive": self.spec.primitive,
            "entity": self.spec.entity,
            "description": self.spec.description,
            "importance": self.metadata.get("importance"),
            "target_relation": self.metadata.get("target_relation"),
            "owner": self.metadata.get("owner"),
            "coverage": self.metadata.get("coverage"),
            "fingerprint": self.fingerprint,
        }


class FeatureStore(ABC):
    @abstractmethod
    def register(self, spec: FeatureSpec, metadata: dict[str, Any],
                 values: pd.Series | None = None) -> FeatureRecord: ...

    @abstractmethod
    def get(self, name: str, version: int | None = None) -> FeatureRecord | None: ...

    @abstractmethod
    def latest_version(self, name: str) -> int | None: ...

    @abstractmethod
    def search(self, **filters: Any) -> list[FeatureRecord]: ...

    @abstractmethod
    def list(self, limit: int = 200) -> list[FeatureRecord]: ...

    @abstractmethod
    def materialize(self, names: list[str], df: pd.DataFrame,
                    versions: dict[str, int] | None = None) -> pd.DataFrame: ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  version INTEGER NOT NULL,
  fingerprint TEXT NOT NULL,
  spec_json TEXT NOT NULL,
  primitive TEXT,
  entity TEXT,
  owner TEXT,
  importance REAL,
  target_relation TEXT,
  description TEXT,
  metadata_json TEXT,
  values_path TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(name, version)
);
CREATE INDEX IF NOT EXISTS idx_features_name ON features(name);
CREATE INDEX IF NOT EXISTS idx_features_entity ON features(entity);
CREATE INDEX IF NOT EXISTS idx_features_owner ON features(owner);
"""


class LocalFeatureStore(FeatureStore):
    """SQLite (catalog) + Parquet (optional value snapshots), cross-run durable."""

    def __init__(self, base_dir: Path | str):
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base / "catalog.sqlite"
        self.values_dir = self.base / "values"
        self.values_dir.mkdir(exist_ok=True)
        self._engine = FeatureEngine()
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        return con

    # --- row <-> record ------------------------------------------------------
    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> FeatureRecord:
        return FeatureRecord(
            spec=FeatureSpec.from_dict(json.loads(row["spec_json"])),
            version=row["version"],
            fingerprint=row["fingerprint"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            values_path=row["values_path"],
        )

    # --- API -----------------------------------------------------------------
    def latest_version(self, name: str) -> int | None:
        with self._connect() as con:
            r = con.execute(
                "SELECT MAX(version) AS v FROM features WHERE name = ?", (name,)
            ).fetchone()
        return r["v"] if r and r["v"] is not None else None

    def register(self, spec: FeatureSpec, metadata: dict[str, Any],
                 values: pd.Series | None = None) -> FeatureRecord:
        fp = spec.fingerprint()
        # idempotency: identical content under the same name → reuse latest version
        latest = self.latest_version(spec.name)
        if latest is not None:
            existing = self.get(spec.name, latest)
            if existing and existing.fingerprint == fp:
                return existing
        version = (latest or 0) + 1

        values_path = None
        if values is not None:
            fdir = self.values_dir / spec.name
            fdir.mkdir(parents=True, exist_ok=True)
            values_path = str(fdir / f"v{version}.parquet")
            values.astype("float64").to_frame(spec.name).to_parquet(values_path)

        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            con.execute(
                """INSERT INTO features
                   (name, version, fingerprint, spec_json, primitive, entity, owner,
                    importance, target_relation, description, metadata_json,
                    values_path, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (spec.name, version, fp, json.dumps(spec.to_dict()), spec.primitive,
                 spec.entity, metadata.get("owner"), metadata.get("importance"),
                 metadata.get("target_relation"), spec.description,
                 json.dumps(metadata, default=str), values_path, created_at),
            )
        return FeatureRecord(spec, version, fp, metadata, created_at, values_path)

    def get(self, name: str, version: int | None = None) -> FeatureRecord | None:
        with self._connect() as con:
            if version is None:
                row = con.execute(
                    "SELECT * FROM features WHERE name = ? ORDER BY version DESC LIMIT 1",
                    (name,),
                ).fetchone()
            else:
                row = con.execute(
                    "SELECT * FROM features WHERE name = ? AND version = ?",
                    (name, version),
                ).fetchone()
        return self._row_to_record(row) if row else None

    def search(self, *, entity: str | None = None, owner: str | None = None,
               primitive: str | None = None, min_importance: float | None = None,
               text: str | None = None, limit: int = 100) -> list[FeatureRecord]:
        # return only the latest version of each matching feature
        clauses, params = ["1=1"], []
        if entity:
            clauses.append("entity = ?"); params.append(entity)
        if owner:
            clauses.append("owner = ?"); params.append(owner)
        if primitive:
            clauses.append("primitive = ?"); params.append(primitive)
        if min_importance is not None:
            clauses.append("importance >= ?"); params.append(min_importance)
        if text:
            clauses.append("(name LIKE ? OR description LIKE ?)")
            params += [f"%{text}%", f"%{text}%"]
        where = " AND ".join(clauses)
        sql = (f"SELECT * FROM features WHERE {where} AND version = "
               f"(SELECT MAX(version) FROM features f2 WHERE f2.name = features.name) "
               f"ORDER BY importance DESC LIMIT ?")
        params.append(limit)
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list(self, limit: int = 200) -> list[FeatureRecord]:
        return self.search(limit=limit)

    def materialize(self, names: list[str], df: pd.DataFrame,
                    versions: dict[str, int] | None = None) -> pd.DataFrame:
        versions = versions or {}
        specs = []
        for name in names:
            rec = self.get(name, versions.get(name))
            if rec is None:
                raise KeyError(f"feature '{name}' not found in catalog")
            specs.append(rec.spec)
        return self._engine.materialize(df, specs)
