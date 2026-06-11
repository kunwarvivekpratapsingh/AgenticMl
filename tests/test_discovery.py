"""Discovery ranks genuine signal, prunes redundancy/leakage, and runs in both
supervised and unsupervised modes."""

from __future__ import annotations

from agentml.data.sources import SyntheticSource
from agentml.features import DatasetSpec, discover_features


def _ds(target):
    return DatasetSpec(entity_key="account_id", timestamp="timestamp",
                       target=target, allowed_windows=("7d",))


def test_supervised_ranks_real_signal_and_prunes():
    df = SyntheticSource(n_rows=4000, seed=7).read()
    obj, summary = discover_features(df, _ds("is_fraud"), max_features=8)

    assert summary["mode"] == "supervised"
    assert summary["n_selected"] > 0
    top = {r["feature"] for r in summary["ranked"][:5]}
    # amount / is_foreign / hour are the true drivers in the synthetic generator
    assert top & {"amount", "is_foreign", "hour"}
    # redundant duplicates (e.g. amount_ratio vs amount_ratio_hist) get pruned
    assert len(summary["pruned"]) > 0


def test_unsupervised_runs_without_target():
    df = SyntheticSource(n_rows=3000, seed=7).read()
    obj, summary = discover_features(df, _ds(None), max_features=8)

    assert summary["mode"] == "unsupervised"
    assert summary["n_selected"] > 0
    assert summary["importance_method"] == "variance*coverage"


def test_selected_specs_are_materializable():
    df = SyntheticSource(n_rows=2000, seed=7).read()
    obj, summary = discover_features(df, _ds("is_fraud"), max_features=6)
    # the selected specs round-trip through the engine into the returned matrix
    assert obj["materialized"].shape[1] == summary["n_selected"]
