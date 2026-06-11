# Agentic ML — Fraud / Risk Scoring

A planner-executor agent that autonomously runs an end-to-end fraud-detection ML
pipeline by calling governed tools. **Claude (Opus 4.8) is the planner;** this
package is the **executor and governance boundary.** The model only emits tool
calls — every consequential action passes through RBAC, policy floors, and (for
irreversible/publish actions) human approval before it runs, and everything is
audited.

This is the open, self-hosted equivalent of Snowflake Cortex Code's "Agentic ML":
the same pipeline stages, but built on the Claude API with infrastructure you
control.

### Agentic feature discovery + durable catalog
Feature engineering is **discovered, not hard-coded**. From a prompt, the agent
profiles the data, asks the user (via `ask_user`) to resolve dataset semantics it
can't infer (entity key, timestamp, target), then **proposes → evaluates → prunes
→ publishes** a feature set. Features are declarative **specs** executed by a
deterministic engine (no LLM-authored code), and published features land in a
**durable, cross-run catalog** (SQLite + Parquet) so data scientists can browse
and reuse them later — with or without the agent. Discovery works both
**supervised** (rank by importance vs the target, drop leakers) and
**unsupervised** (rank by variance × coverage).

## Architecture

```
   user goal
       │
       ▼
   PLANNER  ── Claude Opus 4.8, adaptive thinking, effort=high
       │        (emits tool_use; prompt-cached system prompt + tool schemas)
       ▼
   EXECUTOR LOOP  ── manual agentic loop over the Messages API (agent.py)
       │
       │   every tool call passes through ▼ before it runs
       ▼
   GOVERNANCE  ── RBAC ▸ deploy policy floor ▸ human approval   (governance.py)
       │        + append-only audit log (audit.py)
       ▼
   TOOLS / HANDLERS
   profile · ask_user · propose/evaluate/materialize_features · register(GATED)
           · train · evaluate · explain(SHAP) · deploy(GATED) · catalog browse
       │
       ├─▶ ARTIFACT STORE   ── per-run state; full objects on disk,
       │                       only compact summaries + artifact_id return to Claude
       │
       └─▶ FEATURE CATALOG  ── DURABLE, cross-run (SQLite + Parquet); published
                               feature specs + metadata, reusable by scientists
```

### Why a manual loop (not the SDK auto tool-runner)
`deploy_model` is outward-facing and hard to reverse. The manual loop lets the
**Governor** sit between "Claude requested a tool" and "the tool runs" — the
single most important property for a regulated (e.g. Visa) workflow.

## Directory layout

```
agentic-ml-fraud/
├── README.md
├── pyproject.toml            # metadata, deps, console_script, src-layout config
├── requirements.txt
├── .gitignore
├── .env.example              # ANTHROPIC_API_KEY=
├── src/
│   └── agentml/
│       ├── __init__.py
│       ├── __main__.py       # enables `python -m agentml`
│       ├── config.py         # model, effort, DeployPolicy floor, paths
│       ├── prompts.py        # frozen planner system prompt (cache-stable)
│       ├── agent.py          # run_agent: the manual agentic loop + governance hook
│       ├── governance.py     # Governor: RBAC, permissions, policy floor, approval
│       ├── audit.py          # append-only JSONL audit log
│       ├── artifacts.py      # artifact store (full objects on disk, summaries out)
│       ├── cli.py            # CLI entrypoint; main() -> console_script `agentml`
│       ├── data/
│       │   ├── __init__.py
│       │   └── sources.py    # DataSource, SyntheticSource, CsvSource, HadoopSource
│       ├── ml/
│       │   ├── __init__.py
│       │   └── pipeline.py   # build_profile/features, train_xgb, evaluate, explain
│       ├── features/         # agentic feature discovery + durable catalog
│       │   ├── __init__.py
│       │   ├── spec.py       # FeatureSpec (declarative, fingerprinted)
│       │   ├── primitives.py # governed primitive library (leakage-safe)
│       │   ├── engine.py     # FeatureEngine.materialize + default_fraud_specs
│       │   ├── store.py      # FeatureStore ABC + LocalFeatureStore (SQLite+Parquet)
│       │   ├── dataset_spec.py # DatasetSpec (entity/timestamp/target) + gap detection
│       │   ├── elicit.py     # ask_fn: cli_ask / auto_ask
│       │   └── discovery.py  # candidate_specs, importance, redundancy, discover_features
│       ├── tools/
│       │   ├── __init__.py   # re-exports TOOLS, AgentContext, ToolExecutor
│       │   ├── schemas.py    # the 14 tool JSON schemas (TOOLS)
│       │   └── executor.py   # AgentContext + ToolExecutor (handler dispatch)
│       └── deploy/
│           ├── __init__.py
│           └── backends.py   # MLflow registry + generated FastAPI scoring service
└── tests/
    ├── __init__.py
    ├── test_pipeline.py        # offline ML verification (no API key)
    ├── test_feature_engine.py  # engine reproduces the hand-built recipe
    ├── test_feature_store.py   # catalog register/version/search/materialize
    ├── test_discovery.py       # supervised + unsupervised ranking/pruning
    └── test_elicit.py          # gap detection + ask_user handler
```

## The tools

Claude only ever sees the JSON schemas in `tools/schemas.py`. Permission classes
(`AUTO` vs `GATED`) and RBAC live in `governance.py`.

| Tool | Stage | Permission |
|------|-------|-----------|
| `profile_dataset` | schema, missingness, **class imbalance**, leakage scan, semantics gaps | auto |
| `ask_user` | elicit dataset semantics the agent can't infer | auto |
| `propose_features` | enumerate candidate feature specs from schema + semantics | auto |
| `evaluate_features` | rank/prune candidates (supervised or unsupervised) | auto |
| `materialize_features` | turn selected specs into a model-ready set | auto |
| `register_features` | **publish** selected features to the durable catalog | **GATED** |
| `list_catalog_features` / `get_catalog_feature` | browse/read the catalog | auto |
| `engineer_features` | the original fixed 7-feature recipe (kept for back-compat) | auto |
| `train_model` | XGBoost + HPO, optimizes **PR-AUC** | auto |
| `evaluate_model` | PR/ROC-AUC, confusion matrix, precision@1%, KS | auto |
| `explain_model` | **SHAP** global + local (decline explainability) | auto |
| `deploy_model` | MLflow registry + FastAPI scoring endpoint | **GATED** |
| `query_artifact` | re-read any artifact summary | auto |

RBAC (in `governance.py`):
- **`ml_engineer`** — everything.
- **`feature_engineer`** — feature discovery + catalog only; **cannot** train or deploy.
- **`analyst`** — read-only (`profile_dataset`, `evaluate_model`, `explain_model`,
  `query_artifact`) plus catalog browsing.

Two actions are **GATED** (policy floor + human approval): `register_features`
(publishing to the shared catalog) and `deploy_model`.

## Key design choices

- **Artifact store** (`artifacts.py`): tool outputs (the SHAP matrix, a full
  profile, the fitted model) are persisted to disk; only compact summaries + an
  `artifact_id` go back to Claude. Keeps the context window small and cheap.
- **Prompt caching** (`agent.py`): the frozen system prompt + tool schemas form
  a stable cached prefix; only the growing conversation is full price each turn.
- **Pluggable data source** (`data/sources.py`): `SyntheticSource` runs today;
  `HadoopSource` is a stub where you'd push feature compute down to Spark/Hive
  and return only summaries. The agent + tools do not change when you swap it.
- **Pluggable deploy** (`deploy/backends.py`): registry + serving sit behind one
  handler. It registers to a local MLflow registry (degrading gracefully to
  joblib-only if MLflow is absent) and generates a runnable FastAPI service.
- **Manual loop for governance** (`agent.py` + `governance.py`): the loop exists
  precisely so the Governor can gate the irreversible deploy + publish steps.
- **Declarative feature specs** (`features/`): the agent composes features from a
  governed primitive library via JSON `FeatureSpec`s — never arbitrary code — so
  features are reproducible, leakage-safe (past-only windows), and identifiable by
  content `fingerprint`. The engine reproduces the original hand-built recipe
  exactly (`default_fraud_specs()`), which a test asserts.
- **Durable feature catalog** (`features/store.py`): a pluggable `FeatureStore`
  (local SQLite + Parquet today; swap for Feast/Hadoop later) versions features by
  fingerprint and records importance + lineage, so discovered features outlive a
  single run and are reusable by scientists.

## Install

From inside this project folder (`agentic-ml-fraud/`):

```bash
# core (planner + offline ML pipeline)
pip install -e .

# core + deployment backends (MLflow + FastAPI/uvicorn)
pip install -e ".[deploy]"

# add test tooling
pip install -e ".[test]"
```

This is a `src`-layout package; `pip install -e .` puts `agentml` on the path.

## Run it

```bash
# PowerShell:  $env:ANTHROPIC_API_KEY="..."
export ANTHROPIC_API_KEY=...

agentml                          # console script (synthetic data, interactive deploy approval)
python -m agentml                # equivalent module entrypoint
python -m agentml.cli            # equivalent

agentml --auto-approve           # non-interactive (policy floors still enforced)
agentml --rows 50000 --fraud-rate 0.008
agentml --role analyst           # RBAC: analyst cannot train or deploy
agentml --csv path/to/txns.csv   # use a CSV instead of the synthetic generator

# feature discovery only — discover + publish features, no model
agentml --mode features-only --role feature_engineer --auto-approve
agentml --schema-config dataset.json --csv txns.csv   # provide known semantics upfront
```

Artifacts + the audit log land in `runs/<timestamp>/`; deployed models + the
generated FastAPI app land in `deploys/`; the durable feature catalog lives in
`feature_store/` (cross-run).

### Reusing discovered features (data scientists, no agent / no API key)

Once features are published, browse and materialize them directly:

```bash
agentml features list                                  # browse the catalog
agentml features show amount_ratio                     # one feature's spec + metadata
agentml features materialize amount amount_ratio --csv txns.csv --out feats.parquet
```

Or in code:

```python
from agentml.features import LocalFeatureStore
fs = LocalFeatureStore("feature_store")
recs = fs.search(entity="account_id", min_importance=0.05)
X = fs.materialize([r.spec.name for r in recs], df)    # feature matrix from catalog specs
```

### Serving a deployed model

After a successful deploy, the handler writes `deploys/serve_<model_name>.py`:

```bash
uvicorn serve_fraud_scorer_v1:app --port 8000   # run from the deploys/ dir
# POST /score  {"amount":250,"is_foreign":1,"hour":3,"acct_txn_idx":4,
#               "amount_ratio":6.1,"time_since_last":120,"merchant_freq":0.05}
```

## Tests

The test suite runs entirely **offline (no Anthropic API key)**:

```bash
pip install -e ".[test]"
pytest -q
```

It covers the full ML flow (profile → features → XGBoost+HPO → evaluate → SHAP,
asserting ROC-AUC > 0.7), plus the feature subsystem: the engine reproduces the
hand-built recipe exactly, the catalog round-trips and versions by fingerprint,
discovery ranks genuine signal in both modes, and elicitation fills semantics
gaps. (matplotlib may print a one-time font-cache message — that is harmless.)

## Deployment policy floor (`config.py`)

The agent can only reach the human-approval step if the model clears the
`DeployPolicy` floor:

- **PR-AUC ≥ 0.35** (a realistic floor under heavy fraud imbalance),
- SHAP explanations generated (declines must be explainable), and
- no target leakage flagged during profiling.

Even when the floor passes, deployment still requires explicit human approval
(`cli_approval`, or any injected `approval_fn`). Tune the floor in `DeployPolicy`.

## Path to production (Visa)

1. **Implement `HadoopSource`** (`data/sources.py`) — read from HDFS / query
   Hive/Impala / run PySpark transformations on the cluster and **push feature
   engineering down**, returning only aggregates/samples. The agent and tool
   interface do not change.
2. **Swap the `FeatureStore`** (`features/store.py`) — `LocalFeatureStore`
   (SQLite + Parquet) is the local default; implement the same ABC over Feast or
   a Hadoop-backed store to share the catalog across teams. The agent and tools
   do not change.
3. **Point `deploy_model` at internal infrastructure** (`deploy/backends.py`) —
   your internal model registry + serving cluster; add a Spark batch-scoring
   target for nightly account re-scoring.
4. **Wire `approval_fn`** to your change-management / approval system instead of
   the terminal prompt.
5. **Add drift monitoring + scheduled retraining** — a scheduler that re-runs the
   pipeline on fresh data and watches feature/score drift, with the same
   governance gate on every redeploy.
