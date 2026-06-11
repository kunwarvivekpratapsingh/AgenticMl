"""The declarative engine must faithfully reproduce the original hand-built
feature recipe, and specs must be stable/serializable."""

from __future__ import annotations

import numpy as np

from agentml.data.sources import SyntheticSource
from agentml.features import FeatureEngine, FeatureSpec, default_fraud_specs
from agentml.features.spec import deserialize_specs, serialize_specs
from agentml.ml.pipeline import FEATURE_NAMES, build_features


def test_engine_reproduces_build_features():
    df = SyntheticSource(n_rows=4000, seed=7).read()
    X_old = build_features(df)[0]["X"]
    X_new = FeatureEngine().materialize(df, default_fraud_specs())

    assert list(X_new.columns) == FEATURE_NAMES
    assert X_new.shape == X_old.shape
    assert np.allclose(X_new.to_numpy(), X_old.to_numpy(), rtol=1e-9, atol=1e-9)


def test_fingerprint_is_content_stable():
    a = FeatureSpec("amount", "passthrough", {"column": "amount"}, ("amount",))
    a_renamed = FeatureSpec("amt", "passthrough", {"column": "amount"}, ("amount",))
    a_diff = FeatureSpec("amount", "passthrough", {"column": "balance"}, ("balance",))

    assert a.fingerprint() == a_renamed.fingerprint()   # name doesn't affect identity
    assert a.fingerprint() != a_diff.fingerprint()       # params do


def test_spec_serialization_roundtrip():
    specs = default_fraud_specs()
    restored = deserialize_specs(serialize_specs(specs))
    assert [s.to_dict() for s in restored] == [s.to_dict() for s in specs]


def test_arithmetic_dependency_ordering():
    df = SyntheticSource(n_rows=500).read()
    specs = [
        FeatureSpec("amount", "passthrough", {"column": "amount"}, ("amount",)),
        FeatureSpec("hour", "passthrough", {"column": "hour"}, ("hour",)),
        # arithmetic depends on the two computed columns above
        FeatureSpec("amt_per_hour", "arithmetic",
                    {"op": "ratio", "inputs": ["amount", "hour"]}),
    ]
    X = FeatureEngine().materialize(df, specs)
    assert list(X.columns) == ["amount", "hour", "amt_per_hour"]
