"""Entrypoint.

Agent run (default):
    agentml                                 # full pipeline on synthetic data
    agentml --mode features-only            # discover + publish features, no model
    agentml --role feature_engineer --auto-approve
    agentml --schema-config dataset.json --csv txns.csv

Scientist catalog access (no agent, no API key):
    agentml features list
    agentml features show amount_ratio
    agentml features materialize amount amount_ratio --csv txns.csv --out feats.parquet
"""

from __future__ import annotations

import argparse
import sys
import time

from agentml.agent import run_agent
from agentml.artifacts import ArtifactStore
from agentml.audit import AuditLog
from agentml.config import Settings
from agentml.data.sources import TARGET, CsvSource, SyntheticSource
from agentml.features import DatasetSpec, LocalFeatureStore, auto_ask, cli_ask
from agentml.governance import Governor
from agentml.tools import AgentContext

FULL_GOAL = (
    "Build a production-ready fraud detection model for this transaction dataset. "
    "Profile the data, resolve dataset semantics, discover and register a strong "
    "feature set, then train, evaluate, explain and deploy a model if it clears the bar."
)
FEATURES_ONLY_GOAL = (
    "Discover and publish a strong, reusable feature set for this transaction dataset. "
    "Profile it, resolve the dataset semantics (ask me if anything is unclear), propose "
    "and evaluate candidate features, and register the selected features to the durable "
    "catalog so scientists can reuse them. Do NOT train or deploy a model."
)


# --- scientist-facing catalog CLI (no agent) ---------------------------------
def _features_cli(argv: list[str]) -> None:
    settings = Settings()
    p = argparse.ArgumentParser(prog="agentml features",
                                description="Browse and use the durable feature catalog")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("--limit", type=int, default=50)
    s_show = sub.add_parser("show")
    s_show.add_argument("name")
    s_show.add_argument("--version", type=int)
    s_mat = sub.add_parser("materialize")
    s_mat.add_argument("names", nargs="+")
    s_mat.add_argument("--csv", required=True, help="dataset to compute the features on")
    s_mat.add_argument("--out", help="optional output parquet path")
    args = p.parse_args(argv)

    fs = LocalFeatureStore(settings.feature_store_dir)

    if args.cmd == "list":
        recs = fs.list(limit=args.limit)
        if not recs:
            print("(catalog is empty — run the agent to discover and register features)")
        for r in recs:
            s = r.summary()
            print(f"{s['name']:<28} v{s['version']}  imp={s['importance']}  "
                  f"{s['primitive']:<20} owner={s['owner']}")
    elif args.cmd == "show":
        rec = fs.get(args.name, args.version)
        if rec is None:
            print(f"not found: {args.name}"); sys.exit(1)
        import json
        print(json.dumps({"spec": rec.spec.to_dict(), "metadata": rec.metadata,
                          "version": rec.version, "fingerprint": rec.fingerprint}, indent=2))
    elif args.cmd == "materialize":
        df = CsvSource(args.csv).read()
        X = fs.materialize(args.names, df)
        print(f"materialized {X.shape[1]} features x {X.shape[0]} rows")
        if args.out:
            X.to_parquet(args.out)
            print(f"wrote {args.out}")
        else:
            print(X.head().to_string())


# --- agent run ---------------------------------------------------------------
def _agent_cli(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="Agentic ML — fraud/risk scoring")
    p.add_argument("--goal", default=None)
    p.add_argument("--mode", choices=["full", "features-only"], default="full")
    p.add_argument("--role", default="ml_engineer",
                   choices=["ml_engineer", "feature_engineer", "analyst"])
    p.add_argument("--csv", help="CSV path; default is the synthetic generator")
    p.add_argument("--schema-config", help="JSON dataset-semantics config (entity/timestamp/target)")
    p.add_argument("--rows", type=int, default=20_000)
    p.add_argument("--fraud-rate", type=float, default=0.012)
    p.add_argument("--auto-approve", action="store_true",
                   help="auto-approve gates + auto-answer elicitation (non-interactive)")
    args = p.parse_args(argv)

    settings = Settings()
    run_dir = settings.runs_dir / time.strftime("%Y%m%d-%H%M%S")
    store = ArtifactStore(run_dir)
    audit = AuditLog(run_dir)

    datasource = (CsvSource(args.csv) if args.csv
                  else SyntheticSource(n_rows=args.rows, fraud_rate=args.fraud_rate))

    # dataset semantics: from config if given, else sensible defaults for the synthetic schema
    if args.schema_config:
        dataset_spec = DatasetSpec.from_json(args.schema_config)
    else:
        dataset_spec = DatasetSpec(entity_key="account_id", timestamp="timestamp", target=TARGET)

    # the durable catalog is CROSS-RUN — not under run_dir
    feature_store = LocalFeatureStore(settings.feature_store_dir)

    if args.auto_approve:
        approval_fn = lambda tool, inp, ctx: True
        ask_fn = auto_ask({"entity_key": dataset_spec.entity_key or "",
                           "timestamp": dataset_spec.timestamp or "",
                           "target": dataset_spec.target or ""})
    else:
        approval_fn = None
        ask_fn = cli_ask

    gov_kwargs = {"role": args.role, "policy": settings.policy}
    if approval_fn:
        gov_kwargs["approval_fn"] = approval_fn
    governor = Governor(**gov_kwargs)

    ctx = AgentContext(datasource=datasource, store=store, audit=audit, settings=settings,
                       feature_store=feature_store, dataset_spec=dataset_spec, ask_fn=ask_fn)
    ctx.state["role"] = args.role
    ctx.state["owner"] = args.role

    goal = args.goal or (FEATURES_ONLY_GOAL if args.mode == "features-only" else FULL_GOAL)

    print(f"run dir: {run_dir}\nrole: {args.role}\nmode: {args.mode}\n"
          f"data: {datasource.name}\ncatalog: {settings.feature_store_dir}\n")
    out = run_agent(goal, ctx, governor, settings)
    print(f"\n--- done in {out['turns']} turns. audit: {audit.path} ---")


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "features":
        _features_cli(argv[1:])
    else:
        _agent_cli(argv)


if __name__ == "__main__":
    main()
