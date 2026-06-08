"""ML pipeline compute. Re-exports the core functions so callers can
`from agentml.ml import train_xgb` without reaching into the module path.
"""

from __future__ import annotations

from .pipeline import (
    FEATURE_NAMES,
    build_features,
    build_profile,
    evaluate,
    explain,
    train_xgb,
)

__all__ = [
    "FEATURE_NAMES",
    "build_profile",
    "build_features",
    "train_xgb",
    "evaluate",
    "explain",
]
