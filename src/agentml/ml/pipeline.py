"""The real ML logic behind the tools. Pure-ish compute functions that take
data in and return (object_to_persist, compact_summary). The tools layer wires
these to the artifact store. Everything here is genuine scikit-learn / XGBoost /
SHAP — the pipeline runs end-to-end on the synthetic data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from ..data.sources import TARGET

FEATURE_NAMES = [
    "amount", "is_foreign", "hour",
    "acct_txn_idx", "amount_ratio", "time_since_last", "merchant_freq",
]


# --- 1. Profiling ------------------------------------------------------------
def build_profile(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    pos = int(df[TARGET].sum())
    pos_rate = pos / n if n else 0.0

    missing = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}

    # leakage scan: any single numeric column that near-perfectly predicts target
    leakage = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col == TARGET:
            continue
        try:
            auc = roc_auc_score(df[TARGET], df[col])
        except ValueError:
            continue
        auc = max(auc, 1 - auc)  # direction-agnostic
        if auc >= 0.97:
            leakage.append({"column": col, "univariate_auc": round(auc, 4)})

    return {
        "rows": n,
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "positives": pos,
        "class_balance": {"fraud_rate": round(pos_rate, 5),
                          "imbalance_ratio": round((n - pos) / max(pos, 1), 1)},
        "missing_counts": missing,
        "suspected_leakage": leakage,
        "note": "Severely imbalanced — optimize PR-AUC, not accuracy.",
    }


# --- 2. Feature engineering --------------------------------------------------
def build_features(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    g = df.groupby("account_id", sort=False)

    df["acct_txn_idx"] = g.cumcount()  # velocity proxy: prior txns for this account
    past_mean = g["amount"].transform(lambda s: s.expanding().mean().shift(1))
    df["amount_ratio"] = df["amount"] / (past_mean.fillna(df["amount"]) + 1e-6)
    df["time_since_last"] = (
        g["timestamp"].diff().dt.total_seconds().fillna(7 * 24 * 3600)
    )
    freq = df["merchant_category"].value_counts(normalize=True)
    df["merchant_freq"] = df["merchant_category"].map(freq)

    X = df[FEATURE_NAMES].astype(float)
    y = df[TARGET].astype(int)

    obj = {"X": X, "y": y, "feature_names": FEATURE_NAMES}
    summary = {
        "feature_names": FEATURE_NAMES,
        "n_features": len(FEATURE_NAMES),
        "n_rows": len(X),
        "engineered": ["acct_txn_idx (velocity)", "amount_ratio (vs account history)",
                       "time_since_last", "merchant_freq"],
        "feature_stats": {c: {"mean": round(float(X[c].mean()), 4),
                              "std": round(float(X[c].std()), 4)} for c in FEATURE_NAMES},
    }
    return obj, summary


# --- 3. Training -------------------------------------------------------------
def train_xgb(feature_obj: dict[str, Any], seed: int = 7) -> tuple[dict[str, Any], dict[str, Any]]:
    X, y = feature_obj["X"], feature_obj["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    pos = int(y_tr.sum())
    neg = int((y_tr == 0).sum())
    spw = neg / max(pos, 1)  # class weighting for imbalance

    base = XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr",
        scale_pos_weight=spw, tree_method="hist", random_state=seed, n_jobs=-1,
    )
    grid = {
        "max_depth": [3, 4, 6],
        "n_estimators": [200, 400],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }
    search = RandomizedSearchCV(
        base, grid, n_iter=6, scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=-1,
    )
    search.fit(X_tr, y_tr)
    model = search.best_estimator_

    obj = {
        "model": model,
        "feature_names": feature_obj["feature_names"],
        "X_test": X_te, "y_test": y_te,
        "scale_pos_weight": spw,
    }
    summary = {
        "algorithm": "XGBoost (binary:logistic, aucpr)",
        "cv_pr_auc": round(float(search.best_score_), 4),
        "best_params": search.best_params_,
        "scale_pos_weight": round(spw, 2),
        "n_train": len(X_tr), "n_test": len(X_te),
        "train_fraud_rate": round(pos / len(y_tr), 5),
    }
    return obj, summary


# --- 4. Evaluation -----------------------------------------------------------
def evaluate(model_obj: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    model = model_obj["model"]
    X_te, y_te = model_obj["X_test"], model_obj["y_test"]
    proba = model.predict_proba(X_te)[:, 1]
    preds = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()
    # precision@top-1%: how clean are the highest-risk alerts the bank would review
    k = max(1, int(0.01 * len(proba)))
    top_idx = np.argsort(proba)[-k:]
    precision_at_1pct = float(y_te.to_numpy()[top_idx].mean())
    ks = float(ks_2samp(proba[y_te == 1], proba[y_te == 0]).statistic)

    return {
        "threshold": threshold,
        "pr_auc": round(float(average_precision_score(y_te, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
        "precision_at_top_1pct": round(precision_at_1pct, 4),
        "ks_statistic": round(ks, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


# --- 5. Explainability (SHAP) ------------------------------------------------
def explain(model_obj: dict[str, Any], max_samples: int = 2000) -> tuple[dict[str, Any], dict[str, Any]]:
    import shap

    model = model_obj["model"]
    feats = model_obj["feature_names"]
    X_te = model_obj["X_test"]
    sample = X_te.sample(min(max_samples, len(X_te)), random_state=7)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    global_imp = np.abs(shap_values).mean(axis=0)
    order = np.argsort(global_imp)[::-1]
    ranked = [{"feature": feats[i], "mean_abs_shap": round(float(global_imp[i]), 5)}
              for i in order]

    # a few local explanations (top driver per example) to show declinability
    examples = []
    for row in range(min(3, len(sample))):
        contribs = sorted(zip(feats, shap_values[row]), key=lambda kv: abs(kv[1]), reverse=True)
        examples.append({
            "drivers": [{"feature": f, "shap": round(float(v), 4)} for f, v in contribs[:3]]
        })

    obj = {"shap_values": shap_values, "features": feats, "sample_index": sample.index.tolist()}
    summary = {
        "n_explained": len(sample),
        "global_importance_ranked": ranked,
        "top_feature": ranked[0]["feature"],
        "example_local_explanations": examples,
        "note": "Per-prediction SHAP drivers support adverse-action / decline reasons.",
    }
    return obj, summary
