"""Deployment backends. Re-exports `deploy` so callers can
`from agentml.deploy import deploy` without reaching into the module path.
"""

from __future__ import annotations

from .backends import deploy

__all__ = ["deploy"]
