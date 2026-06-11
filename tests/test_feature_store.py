"""The durable catalog: register, version by content, search, and re-materialize."""

from __future__ import annotations

from agentml.data.sources import SyntheticSource
from agentml.features import FeatureSpec, LocalFeatureStore


def _spec(name="amount", column="amount"):
    return FeatureSpec(name, "passthrough", {"column": column}, (column,),
                       description="raw value")


def test_register_search_get_materialize_roundtrip(tmp_path):
    fs = LocalFeatureStore(tmp_path / "fs")
    rec = fs.register(_spec(), {"owner": "ds_team", "importance": 0.5,
                                "target_relation": "supervised"})
    assert rec.version == 1

    found = fs.search(owner="ds_team")
    assert len(found) == 1 and found[0].spec.name == "amount"

    got = fs.get("amount")
    assert got is not None and got.metadata["importance"] == 0.5

    df = SyntheticSource(n_rows=300).read()
    X = fs.materialize(["amount"], df)
    assert X.shape == (300, 1) and list(X.columns) == ["amount"]


def test_identical_spec_is_idempotent(tmp_path):
    fs = LocalFeatureStore(tmp_path / "fs")
    v1 = fs.register(_spec(), {"owner": "a"})
    v1b = fs.register(_spec(), {"owner": "a"})          # same content
    assert v1.version == v1b.version == 1


def test_changed_params_bumps_version(tmp_path):
    fs = LocalFeatureStore(tmp_path / "fs")
    fs.register(_spec(column="amount"), {"owner": "a"})
    v2 = fs.register(_spec(column="balance"), {"owner": "a"})  # same name, new content
    assert v2.version == 2
    assert fs.latest_version("amount") == 2


def test_value_snapshot_parquet(tmp_path):
    import pandas as pd
    fs = LocalFeatureStore(tmp_path / "fs")
    values = pd.Series([1.0, 2.0, 3.0], name="amount")
    rec = fs.register(_spec(), {"owner": "a"}, values=values)
    assert rec.values_path is not None
    back = pd.read_parquet(rec.values_path)
    assert back["amount"].tolist() == [1.0, 2.0, 3.0]
