"""Feature discovery + durable catalog subsystem.

Public surface for both the agent (via tools) and data scientists (direct use):

    from agentml.features import (
        FeatureSpec, FeatureEngine, default_fraud_specs,
        FeatureStore, LocalFeatureStore,
        DatasetSpec, discover_features, candidate_specs,
    )
"""

from __future__ import annotations

from .dataset_spec import DatasetSpec
from .discovery import candidate_specs, discover_features, feature_stats
from .elicit import AskFn, auto_ask, cli_ask
from .engine import FeatureEngine, default_fraud_specs
from .spec import FeatureSpec, deserialize_specs, serialize_specs
from .store import FeatureRecord, FeatureStore, LocalFeatureStore

__all__ = [
    "FeatureSpec", "serialize_specs", "deserialize_specs",
    "FeatureEngine", "default_fraud_specs",
    "FeatureStore", "LocalFeatureStore", "FeatureRecord",
    "DatasetSpec",
    "discover_features", "candidate_specs", "feature_stats",
    "AskFn", "cli_ask", "auto_ask",
]
