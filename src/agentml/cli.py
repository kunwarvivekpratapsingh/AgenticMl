"""Entrypoint. Wires a data source, run directory, governance, and kicks off the
agent on a goal.

    export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
    agentml
    agentml --rows 50000 --fraud-rate 0.008 --auto-approve
    python -m agentml.cli                # equivalent to the `agentml` console script
"""

from __future__ import annotations

import argparse
import time

from agentml.agent import run_agent
from agentml.artifacts import ArtifactStore
from agentml.audit import AuditLog
from agentml.config import Settings
from agentml.data.sources import CsvSource, SyntheticSource
from agentml.governance import Governor
from agentml.tools import AgentContext

DEFAULT_GOAL = (
    "Build a production-ready fraud detection model for this transaction dataset. "
    "Profile the data, engineer features, train and evaluate a model, explain it, "
    "and deploy it if it meets the quality bar."
)


def main() -> None:
    p = argparse.ArgumentParser(description="Agentic ML — fraud/risk scoring")
    p.add_argument("--goal", default=DEFAULT_GOAL)
    p.add_argument("--role", default="ml_engineer", choices=["ml_engineer", "analyst"])
    p.add_argument("--csv", help="CSV path; default is the synthetic generator")
    p.add_argument("--rows", type=int, default=20_000)
    p.add_argument("--fraud-rate", type=float, default=0.012)
    p.add_argument("--auto-approve", action="store_true",
                   help="auto-approve the deploy gate (non-interactive demos)")
    args = p.parse_args()

    settings = Settings()
    run_dir = settings.runs_dir / time.strftime("%Y%m%d-%H%M%S")
    store = ArtifactStore(run_dir)
    audit = AuditLog(run_dir)

    datasource = (CsvSource(args.csv) if args.csv
                  else SyntheticSource(n_rows=args.rows, fraud_rate=args.fraud_rate))

    approval = (lambda tool, inp, ctx: True) if args.auto_approve else None
    gov_kwargs = {"role": args.role, "policy": settings.policy}
    if approval:
        gov_kwargs["approval_fn"] = approval
    governor = Governor(**gov_kwargs)

    ctx = AgentContext(datasource=datasource, store=store, audit=audit, settings=settings)

    print(f"run dir: {run_dir}\nrole: {args.role}\ndata: {datasource.name}\n")
    out = run_agent(args.goal, ctx, governor, settings)
    print(f"\n--- done in {out['turns']} turns. audit: {audit.path} ---")


if __name__ == "__main__":
    main()
