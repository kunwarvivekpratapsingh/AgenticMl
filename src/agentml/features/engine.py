"""Deterministic feature engine.

Executes a list of FeatureSpecs against a DataFrame. No randomness, stable sort,
fixed epsilon — the same (df, specs) always yields the same values, which is
what makes catalog features reproducible across runs.
"""

from __future__ import annotations

import pandas as pd

from .primitives import PRIMITIVES, validate_spec
from .spec import FeatureSpec


class FeatureEngine:
    def validate(self, specs: list[FeatureSpec]) -> None:
        names = [s.name for s in specs]
        if len(names) != len(set(names)):
            raise ValueError("duplicate feature names in spec set")
        for s in specs:
            validate_spec(s)

    def _order_timestamp(self, specs: list[FeatureSpec]) -> str | None:
        for s in specs:
            if s.timestamp:
                return s.timestamp
        return None

    def materialize(self, df: pd.DataFrame, specs: list[FeatureSpec]) -> pd.DataFrame:
        """Compute all specs and return a DataFrame with one column per spec,
        in spec order. If any spec is time-ordered, rows are returned sorted by
        that timestamp (matching the leakage-safe, past-only computation)."""
        self.validate(specs)

        ts = self._order_timestamp(specs)
        work = (df.sort_values(ts).reset_index(drop=True).copy() if ts
                else df.copy())

        available = set(work.columns)
        remaining = list(specs)
        # multi-pass: arithmetic specs may depend on earlier computed columns
        while remaining:
            progressed = False
            still: list[FeatureSpec] = []
            for spec in remaining:
                prim = PRIMITIVES[spec.primitive]
                if prim.reads_computed:
                    inputs = spec.params.get("inputs", [])
                    if not all(col in available for col in inputs):
                        still.append(spec)
                        continue
                work[spec.name] = prim.fn(work, spec)
                available.add(spec.name)
                progressed = True
            remaining = still
            if not progressed and remaining:
                unresolved = [s.name for s in remaining]
                raise ValueError(f"unresolvable feature dependencies: {unresolved}")

        return work[[s.name for s in specs]].astype(float)


def default_fraud_specs() -> list[FeatureSpec]:
    """The 7 hand-built fraud features expressed as specs. Materializing these
    reproduces `ml.pipeline.build_features` exactly — the equivalence anchor that
    proves the declarative engine is faithful to the original recipe."""
    return [
        FeatureSpec("amount", "passthrough", {"column": "amount"}, ("amount",),
                    description="Transaction amount."),
        FeatureSpec("is_foreign", "binary_flag", {"column": "is_foreign"}, ("is_foreign",),
                    description="Cross-border flag."),
        FeatureSpec("hour", "passthrough", {"column": "hour"}, ("hour",),
                    description="Hour of day."),
        FeatureSpec("acct_txn_idx", "expanding_count", {}, ("account_id",),
                    entity="account_id", timestamp="timestamp",
                    description="Velocity: prior transactions for this account."),
        FeatureSpec("amount_ratio", "expanding_mean_ratio",
                    {"column": "amount", "eps": 1e-6}, ("amount",),
                    entity="account_id", timestamp="timestamp",
                    description="Amount vs the account's historical mean."),
        FeatureSpec("time_since_last", "time_since_last",
                    {"default_seconds": 7 * 24 * 3600}, ("timestamp",),
                    entity="account_id", timestamp="timestamp",
                    description="Seconds since the account's previous transaction."),
        FeatureSpec("merchant_freq", "category_frequency",
                    {"column": "merchant_category", "normalize": True},
                    ("merchant_category",),
                    description="Frequency encoding of merchant category."),
    ]
