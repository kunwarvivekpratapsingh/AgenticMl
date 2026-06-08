"""Agentic ML — a planner-executor agent for fraud/risk-scoring pipelines.

Claude is the planner; this package is the executor + governance boundary.
The agent only emits tool calls; every consequential action passes through
the governance layer before a handler runs.
"""

__version__ = "0.1.0"
