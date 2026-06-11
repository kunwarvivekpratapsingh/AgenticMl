"""Governed primitive library.

Each primitive is a small, parameterized, deterministic transform that turns
columns of a (already-ordered) DataFrame into one feature Series. The agent
cannot write code — it can only compose these primitives via FeatureSpecs, which
keeps feature generation safe, reproducible, and auditable.

LEAKAGE SAFETY: any primitive that looks across rows of the same entity uses
strictly PRIOR rows (shift(1) / expanding().shift(1) / rolling closed="left"),
so a row never sees its own or future information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from .spec import FeatureSpec

EPS = 1e-6
DEFAULT_TIME_SINCE = 7 * 24 * 3600  # seconds, for an entity's first transaction


@dataclass(frozen=True)
class Primitive:
    name: str
    fn: Callable[[pd.DataFrame, FeatureSpec], pd.Series]
    leakage_safe: bool = True
    needs_entity: bool = False
    needs_timestamp: bool = False
    # arithmetic reads other computed columns, not raw source_columns
    reads_computed: bool = False


# --- primitive implementations ----------------------------------------------
def _passthrough(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    return df[spec.params["column"]]


def _binary_flag(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    return df[spec.params["column"]].astype(float)


def _time_component(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    part = spec.params.get("part", "hour")
    ts = pd.to_datetime(df[spec.params["column"]])
    return getattr(ts.dt, part)


def _expanding_count(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    # velocity proxy: number of PRIOR transactions for this entity
    return df.groupby(spec.entity, sort=False).cumcount()


def _expanding_mean_ratio(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    col = spec.params["column"]
    eps = spec.params.get("eps", EPS)
    g = df.groupby(spec.entity, sort=False)
    past_mean = g[col].transform(lambda s: s.expanding().mean().shift(1))
    return df[col] / (past_mean.fillna(df[col]) + eps)


def _time_since_last(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    default = spec.params.get("default_seconds", DEFAULT_TIME_SINCE)
    g = df.groupby(spec.entity, sort=False)
    return g[spec.timestamp].diff().dt.total_seconds().fillna(default)


def _category_frequency(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    # target-free frequency encoding (no label used → no leakage)
    col = spec.params["column"]
    freq = df[col].value_counts(normalize=spec.params.get("normalize", True))
    return df[col].map(freq)


def _rolling_window_agg(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    """Past-only rolling aggregate over a time window per entity (closed='left')."""
    col = spec.params["column"]
    agg = spec.params.get("agg", "mean")
    window = spec.window or spec.params.get("window", "24h")
    out = pd.Series(index=df.index, dtype="float64")
    for _, idx in df.groupby(spec.entity, sort=False).groups.items():
        sub = df.loc[idx, [spec.timestamp, col]].set_index(spec.timestamp).sort_index()
        rolled = sub[col].rolling(window, closed="left").agg(agg)
        out.loc[idx] = rolled.to_numpy()
    return out


def _arithmetic(df: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    op = spec.params["op"]
    a, b = spec.params["inputs"]
    eps = spec.params.get("eps", EPS)
    sa, sb = df[a], df[b]
    if op == "ratio":
        return sa / (sb + eps)
    if op == "diff":
        return sa - sb
    if op == "sum":
        return sa + sb
    if op == "product":
        return sa * sb
    raise ValueError(f"unknown arithmetic op: {op}")


PRIMITIVES: dict[str, Primitive] = {
    "passthrough": Primitive("passthrough", _passthrough),
    "binary_flag": Primitive("binary_flag", _binary_flag),
    "time_component": Primitive("time_component", _time_component),
    "expanding_count": Primitive("expanding_count", _expanding_count,
                                 needs_entity=True),
    "expanding_mean_ratio": Primitive("expanding_mean_ratio", _expanding_mean_ratio,
                                      needs_entity=True),
    "time_since_last": Primitive("time_since_last", _time_since_last,
                                 needs_entity=True, needs_timestamp=True),
    "category_frequency": Primitive("category_frequency", _category_frequency),
    "rolling_window_agg": Primitive("rolling_window_agg", _rolling_window_agg,
                                    needs_entity=True, needs_timestamp=True),
    "arithmetic": Primitive("arithmetic", _arithmetic, reads_computed=True),
}


def validate_spec(spec: FeatureSpec) -> None:
    """Raise ValueError if a spec is malformed. The engine calls this before
    executing, so the agent gets a clear is_error result rather than a crash."""
    if spec.primitive not in PRIMITIVES:
        raise ValueError(f"unknown primitive '{spec.primitive}' for feature '{spec.name}'")
    prim = PRIMITIVES[spec.primitive]
    if prim.needs_entity and not spec.entity:
        raise ValueError(f"feature '{spec.name}' ({spec.primitive}) requires an entity")
    if prim.needs_timestamp and not spec.timestamp:
        raise ValueError(f"feature '{spec.name}' ({spec.primitive}) requires a timestamp")
    # primitives that read a single named column
    if spec.primitive in {"passthrough", "binary_flag", "time_component",
                           "expanding_mean_ratio", "category_frequency",
                           "rolling_window_agg"} and "column" not in spec.params:
        raise ValueError(f"feature '{spec.name}' ({spec.primitive}) requires params.column")
    if spec.primitive == "arithmetic":
        if "op" not in spec.params or len(spec.params.get("inputs", [])) != 2:
            raise ValueError(f"feature '{spec.name}' (arithmetic) needs op + 2 inputs")
