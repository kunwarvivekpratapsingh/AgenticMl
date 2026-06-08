"""Data access adapters. Re-exports the source interface and implementations so
callers can `from agentml.data import SyntheticSource` without reaching into
the module path.
"""

from __future__ import annotations

from .sources import TARGET, CsvSource, DataSource, HadoopSource, SyntheticSource

__all__ = ["TARGET", "DataSource", "SyntheticSource", "CsvSource", "HadoopSource"]
