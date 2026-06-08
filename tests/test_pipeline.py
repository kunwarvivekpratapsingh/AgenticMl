"""Offline verification of the ML pipeline — NO Anthropic API key required.

Exercises the full synthetic pipeline end-to-end (profile -> features ->
XGBoost+HPO -> evaluate -> SHAP) and asserts the model learns real signal and
that SHAP returns a ranked feature list. Uses a small dataset so it runs fast.
"""

from __future__ import annotations

from agentml.data.sources import TARGET, SyntheticSource
from agentml.ml.pipeline import (
    FEATURE_NAMES,
    build_features,
    build_profile,
    evaluate,
    explain,
    train_xgb,
)


def test_pipeline_end_to_end():
    # 1. Data
    df = SyntheticSource(n_rows=7000, fraud_rate=0.012, seed=7).read()
    assert len(df) == 7000
    assert TARGET in df.columns
    assert df[TARGET].sum() > 0, "synthetic data must contain some fraud"

    # 2. Profile
    profile = build_profile(df)
    assert profile["rows"] == 7000
    assert profile["positives"] > 0
    assert 0.0 < profile["class_balance"]["fraud_rate"] < 0.5
    # synthetic generator is signal-driven, not leakage-driven
    assert profile["suspected_leakage"] == []

    # 3. Features
    feature_obj, feat_summary = build_features(df)
    assert feat_summary["feature_names"] == FEATURE_NAMES
    assert feature_obj["X"].shape[1] == len(FEATURE_NAMES)
    assert len(feature_obj["y"]) == len(feature_obj["X"])

    # 4. Train (XGBoost + randomized hyperparameter search)
    model_obj, train_summary = train_xgb(feature_obj, seed=7)
    assert model_obj["model"] is not None
    assert train_summary["cv_pr_auc"] > 0.0

    # 5. Evaluate — model must learn genuine signal
    metrics = evaluate(model_obj, threshold=0.5)
    assert metrics["roc_auc"] > 0.7, f"ROC-AUC too low: {metrics['roc_auc']}"
    assert metrics["pr_auc"] > 0.0

    # 6. Explain — SHAP returns a ranked feature list
    shap_obj, shap_summary = explain(model_obj, max_samples=500)
    ranked = shap_summary["global_importance_ranked"]
    assert isinstance(ranked, list) and len(ranked) == len(FEATURE_NAMES)
    assert all("feature" in r and "mean_abs_shap" in r for r in ranked)
    # ranking is descending by mean |SHAP|
    scores = [r["mean_abs_shap"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    assert shap_summary["top_feature"] == ranked[0]["feature"]
