"""Feature discovery — propose candidate features, evaluate them, and select a
good non-redundant set.

Supervised (target present): rank candidates by predictive importance vs the
target (mutual information by default), drop leakers, prune correlated pairs.
Unsupervised (no target): rank by variance x coverage, prune redundancy and
near-constants. Returns (obj, summary) like the ml.pipeline functions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from .engine import FeatureEngine, default_fraud_specs
from .dataset_spec import DatasetSpec
from .spec import FeatureSpec

LEAKAGE_AUC = 0.97  # same heuristic as ml.pipeline.build_profile


def candidate_specs(df: pd.DataFrame, ds: DatasetSpec) -> list[FeatureSpec]:
    """Deterministically enumerate candidate features from the schema + semantics.
    Always includes the proven default fraud features whose columns are present."""
    cols = set(df.columns)
    entity = ds.entity_key if ds.entity_key in cols else None
    ts = ds.timestamp if ds.timestamp in cols else None
    skip = {ds.target, entity, ts}

    specs: list[FeatureSpec] = []
    seen: set[str] = set()

    def add(s: FeatureSpec) -> None:
        if s.name in seen:
            return
        if not all(c in cols for c in s.source_columns):
            return
        if s.entity and s.entity not in cols:
            return
        if s.timestamp and s.timestamp not in cols:
            return
        specs.append(s)
        seen.add(s.name)

    # 1. proven defaults that fit this schema
    for s in default_fraud_specs():
        add(s)

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in skip]
    cat_cols = [c for c in df.columns
                if (df[c].dtype == object or str(df[c].dtype).startswith("category"))
                and c not in skip]

    # 2. generic candidates from dtypes
    for c in num_cols:
        add(FeatureSpec(c, "passthrough", {"column": c}, (c,), description=f"Raw {c}."))
    for c in cat_cols:
        add(FeatureSpec(f"{c}_freq", "category_frequency",
                        {"column": c, "normalize": True}, (c,),
                        description=f"Frequency encoding of {c}."))
    if ts:
        add(FeatureSpec("hour_of_day", "time_component", {"column": ts, "part": "hour"},
                        (ts,), timestamp=ts, description="Hour from timestamp."))
        add(FeatureSpec("day_of_week", "time_component", {"column": ts, "part": "dayofweek"},
                        (ts,), timestamp=ts, description="Day of week from timestamp."))
    if entity and ts:
        add(FeatureSpec("txn_velocity", "expanding_count", {}, (entity,),
                        entity=entity, timestamp=ts,
                        description="Prior transactions for this entity."))
        add(FeatureSpec("secs_since_last", "time_since_last",
                        {"default_seconds": 7 * 24 * 3600}, (ts,),
                        entity=entity, timestamp=ts,
                        description="Seconds since the entity's last event."))
        for c in num_cols:
            add(FeatureSpec(f"{c}_ratio_hist", "expanding_mean_ratio", {"column": c},
                            (c,), entity=entity, timestamp=ts,
                            description=f"{c} vs the entity's historical mean."))
            for w in ds.allowed_windows:
                if w == "all":
                    continue
                add(FeatureSpec(f"{c}_roll_{w}_mean", "rolling_window_agg",
                                {"column": c, "agg": "mean"}, (c,),
                                entity=entity, timestamp=ts, window=w,
                                description=f"Rolling {w} mean of {c} for the entity."))
    return specs


def feature_stats(M: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for c in M.columns:
        col = M[c]
        null_rate = float(col.isna().mean())
        out[c] = {
            "coverage": round(1 - null_rate, 4),
            "null_rate": round(null_rate, 4),
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
            "n_unique": int(col.nunique(dropna=True)),
            "variance": round(float(col.var()), 6),
        }
    return out


def supervised_importance(M: pd.DataFrame, y: pd.Series, method: str = "mutual_info") -> dict[str, float]:
    if method == "model":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=120, max_depth=4, tree_method="hist",
                          random_state=7, n_jobs=-1)
        m.fit(M, y)
        return {c: float(s) for c, s in zip(M.columns, m.feature_importances_)}
    scores = mutual_info_classif(M, y, random_state=7)
    return {c: float(s) for c, s in zip(M.columns, scores)}


def redundancy(M: pd.DataFrame, threshold: float) -> list[tuple[str, str, float]]:
    corr = M.corr().abs()
    cols = list(M.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr.iloc[i, j]
            if pd.notna(c) and c >= threshold:
                pairs.append((cols[i], cols[j], float(c)))
    return pairs


def discover_features(df: pd.DataFrame, ds: DatasetSpec,
                      candidates: list[FeatureSpec] | None = None,
                      max_features: int = 20, corr_threshold: float = 0.95,
                      importance_method: str = "mutual_info") -> tuple[dict[str, Any], dict[str, Any]]:
    eng = FeatureEngine()
    cands = candidates or candidate_specs(df, ds)
    M = eng.materialize(df, cands)
    spec_by_name = {s.name: s for s in cands}

    pruned: list[dict[str, Any]] = []
    keep = []
    for c in M.columns:
        if M[c].isna().all():
            pruned.append({"feature": c, "reason": "all-null"})
        elif M[c].nunique(dropna=True) <= 1:
            pruned.append({"feature": c, "reason": "constant"})
        else:
            keep.append(c)
    M = M[keep]
    stats = feature_stats(M)

    supervised = bool(ds.target and ds.target in df.columns)
    leakage_dropped: list[dict[str, Any]] = []

    if supervised:
        ts = ds.timestamp if (ds.timestamp and ds.timestamp in df.columns) else None
        y = (df.sort_values(ts).reset_index(drop=True)[ds.target] if ts
             else df[ds.target].reset_index(drop=True)).astype(int)
        Mf = M.fillna(M.median(numeric_only=True))
        for c in Mf.columns:
            try:
                auc = roc_auc_score(y, Mf[c])
            except ValueError:
                continue
            auc = max(auc, 1 - auc)
            if auc >= LEAKAGE_AUC:
                leakage_dropped.append({"feature": c, "univariate_auc": round(float(auc), 4)})
        leak = {d["feature"] for d in leakage_dropped}
        keep2 = [c for c in M.columns if c not in leak]
        M, Mf = M[keep2], Mf[keep2]
        scores = supervised_importance(Mf, y, importance_method)
        mode = "supervised"
    else:
        scores = {c: float(stats[c]["variance"]) * float(stats[c]["coverage"]) for c in M.columns}
        mode = "unsupervised"

    # redundancy prune: among correlated pairs, drop the lower-scored feature
    drop: set[str] = set()
    for a, b, corr in redundancy(M.fillna(0.0), corr_threshold):
        if a in drop or b in drop:
            continue
        lower, higher = (b, a) if scores.get(a, 0) >= scores.get(b, 0) else (a, b)
        drop.add(lower)
        pruned.append({"feature": lower,
                       "reason": f"redundant (|corr|={round(corr, 3)} with {higher})"})

    ranked = [c for c in sorted(scores, key=lambda k: scores[k], reverse=True) if c not in drop]
    selected = ranked[:max_features]
    selected_specs = [spec_by_name[n] for n in selected]

    obj = {
        "selected_specs": selected_specs,
        "materialized": M[selected],
        "scores": scores,
        "target": ds.target if supervised else None,
    }
    summary = {
        "mode": mode,
        "n_candidates": len(cands),
        "n_selected": len(selected),
        "importance_method": importance_method if supervised else "variance*coverage",
        "ranked": [{"feature": n, "score": round(float(scores[n]), 5),
                    "coverage": stats[n]["coverage"]} for n in selected],
        "pruned": pruned[:25],
        "leakage_dropped": leakage_dropped,
    }
    return obj, summary
