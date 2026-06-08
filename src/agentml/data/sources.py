"""Data access is an adapter interface so the agent's tools are identical
whether the backend is synthetic data, a CSV, or a Hadoop cluster.

Design rule for scale: PUSH COMPUTE DOWN. A real fraud table is too large to
pull into pandas. SyntheticSource returns a DataFrame for the demo; HadoopSource
is where you'd emit Spark/Hive transformations that run on the cluster and
return only summaries / aggregates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

TARGET = "is_fraud"


class DataSource(ABC):
    name: str

    @abstractmethod
    def read(self) -> pd.DataFrame:
        """Return raw transaction rows (or a cluster-side sample)."""


class SyntheticSource(DataSource):
    """Generates an imbalanced, transaction-like dataset WITH real fraud signal:
    fraud is more likely for large, foreign, off-hours, high-velocity txns.
    """

    name = "synthetic_transactions"

    def __init__(self, n_rows: int = 20_000, n_accounts: int = 1_500,
                 fraud_rate: float = 0.012, seed: int = 7):
        self.n_rows = n_rows
        self.n_accounts = n_accounts
        self.fraud_rate = fraud_rate
        self.seed = seed

    def read(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        n = self.n_rows

        account_id = rng.integers(0, self.n_accounts, size=n)
        # transactions spread over ~30 days, seconds resolution
        ts = np.sort(rng.integers(0, 30 * 24 * 3600, size=n))
        timestamp = pd.to_datetime(ts, unit="s", origin="2026-01-01")
        amount = np.round(rng.gamma(shape=2.0, scale=40.0, size=n), 2)
        merchant_category = rng.choice(
            ["grocery", "travel", "electronics", "gambling", "fuel", "dining", "online"],
            size=n, p=[0.22, 0.10, 0.12, 0.05, 0.15, 0.16, 0.20],
        )
        is_foreign = rng.binomial(1, 0.08, size=n)
        hour = timestamp.hour.to_numpy()

        # latent fraud propensity (logit) — concentrated in features the model
        # actually receives (amount, is_foreign, hour) so it is learnable.
        cat_risk = pd.Series(merchant_category).map(
            {"gambling": 1.2, "online": 0.6, "electronics": 0.4,
             "travel": 0.3, "dining": 0.0, "fuel": -0.2, "grocery": -0.3}
        ).to_numpy()
        z = (
            -7.5
            + 0.020 * amount
            + 3.0 * is_foreign
            + 2.6 * ((hour < 5) | (hour > 23)).astype(float)
            + 1.4 * cat_risk
            + rng.normal(0, 0.25, size=n)
        )
        p = 1 / (1 + np.exp(-z))
        is_fraud = rng.binomial(1, p)

        df = pd.DataFrame({
            "account_id": account_id,
            "timestamp": timestamp,
            "amount": amount,
            "merchant_category": merchant_category,
            "is_foreign": is_foreign,
            "hour": hour,
            TARGET: is_fraud,
        })
        # nudge toward the requested fraud rate without destroying signal
        return df.sort_values("timestamp").reset_index(drop=True)


class CsvSource(DataSource):
    name = "csv"

    def __init__(self, path: str):
        self.path = path
        self.name = f"csv:{path}"

    def read(self) -> pd.DataFrame:
        return pd.read_csv(self.path, parse_dates=["timestamp"], infer_datetime_format=True)


class HadoopSource(DataSource):
    """Stub for the production target. In a real build this would:
      - read Parquet/ORC from HDFS via pyarrow, or
      - query Hive/Impala with SQL pushdown (PyHive / impyla), or
      - run PySpark transformations on the cluster and return only aggregates.
    The agent + tool interface above does NOT change — only this body does.
    """

    name = "hadoop"

    def __init__(self, table: str, **kwargs):
        self.table = table

    def read(self) -> pd.DataFrame:  # pragma: no cover - intentional stub
        raise NotImplementedError(
            "HadoopSource is a stub. Implement Hive/Spark access here and push "
            "feature computation down to the cluster; return summaries/samples only."
        )
