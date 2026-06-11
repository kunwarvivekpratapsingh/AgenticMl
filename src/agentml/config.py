"""Central configuration. Kept free of timestamps / per-run IDs so the system
prompt and tool schemas stay byte-stable for prompt caching."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- Model / inference -------------------------------------------------------
# Fraud-pipeline reasoning is correctness-sensitive -> Opus + high effort.
MODEL = "claude-opus-4-8"
MAX_TOKENS = 16_000
EFFORT = "high"            # low | medium | high | max
THINKING = {"type": "adaptive"}
MAX_AGENT_TURNS = 40       # hard ceiling on the agentic loop

# --- Deployment policy floor -------------------------------------------------
# The agent may only REACH the human-approval step if these are satisfied.
@dataclass(frozen=True)
class DeployPolicy:
    min_pr_auc: float = 0.35         # PR-AUC floor — realistic under heavy imbalance
    require_shap: bool = True        # explainability is mandatory for declines
    forbid_leakage: bool = True      # block deploy if profiling flagged leakage


# --- Paths -------------------------------------------------------------------
RUNS_DIR = Path("runs")                  # per-run artifacts + audit log live here
DEPLOY_DIR = Path("deploys")             # generated serving apps + MLflow models
FEATURE_STORE_DIR = Path("feature_store")  # CROSS-RUN durable feature catalog


@dataclass
class Settings:
    model: str = MODEL
    max_tokens: int = MAX_TOKENS
    effort: str = EFFORT
    max_turns: int = MAX_AGENT_TURNS
    policy: DeployPolicy = field(default_factory=DeployPolicy)
    runs_dir: Path = RUNS_DIR
    deploy_dir: Path = DEPLOY_DIR
    feature_store_dir: Path = FEATURE_STORE_DIR
