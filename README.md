# Agentic ML — Fraud / Risk Scoring

A planner-executor agent that autonomously runs an end-to-end fraud-detection ML
pipeline by calling governed tools. **Claude (Opus 4.8) is the planner;** this
package is the **executor and governance boundary.** The model only emits tool
calls — every consequential action passes through RBAC, a deployment policy
floor, and (for deployment) human approval before it runs, and everything is
audited.

This is the open, self-hosted equivalent of Snowflake Cortex Code's "Agentic ML":
the same pipeline stages, but built on the Claude API with infrastructure you
control.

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
   profile · engineer_features · train · evaluate · explain(SHAP) · deploy(GATED)
       │
       ▼
   ARTIFACT STORE  ── shared pipeline state; full objects on disk,
                      only compact summaries + artifact_id return to Claude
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
│       ├── tools/
│       │   ├── __init__.py   # re-exports TOOLS, AgentContext, ToolExecutor
│       │   ├── schemas.py    # the 7 tool JSON schemas (TOOLS)
│       │   └── executor.py   # AgentContext + ToolExecutor (handler dispatch)
│       └── deploy/
│           ├── __init__.py
│           └── backends.py   # MLflow registry + generated FastAPI scoring service
└── tests/
    ├── __init__.py
    └── test_pipeline.py      # offline ML verification (no API key needed)
```

## The tools

Claude only ever sees the JSON schemas in `tools/schemas.py`. Permission classes
(`AUTO` vs `GATED`) and RBAC live in `governance.py`.

| Tool | Stage | Permission |
|------|-------|-----------|
| `profile_dataset` | schema, missingness, **class imbalance**, leakage scan | auto |
| `engineer_features` | velocity, amount-vs-history, recency, merchant signals | auto |
| `train_model` | XGBoost + HPO, optimizes **PR-AUC** | auto |
| `evaluate_model` | PR/ROC-AUC, confusion matrix, precision@1%, KS | auto |
| `explain_model` | **SHAP** global + local (decline explainability) | auto |
| `deploy_model` | MLflow registry + FastAPI scoring endpoint | **GATED** |
| `query_artifact` | re-read any artifact summary | auto |

RBAC: `ml_engineer` may call everything; `analyst` is restricted to read-only
tools (`profile_dataset`, `evaluate_model`, `explain_model`, `query_artifact`).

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
  precisely so the Governor can gate the irreversible deploy step.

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

agentml --auto-approve           # non-interactive (policy floor still enforced)
agentml --rows 50000 --fraud-rate 0.008
agentml --role analyst           # RBAC: analyst cannot train or deploy
agentml --csv path/to/txns.csv   # use a CSV instead of the synthetic generator
```

Artifacts + the audit log land in `runs/<timestamp>/`; deployed models + the
generated FastAPI app land in `deploys/`.

### Serving a deployed model

After a successful deploy, the handler writes `deploys/serve_<model_name>.py`:

```bash
uvicorn serve_fraud_scorer_v1:app --port 8000   # run from the deploys/ dir
# POST /score  {"amount":250,"is_foreign":1,"hour":3,"acct_txn_idx":4,
#               "amount_ratio":6.1,"time_since_last":120,"merchant_freq":0.05}
```

## Tests

The pipeline test exercises the full synthetic flow (profile → features →
XGBoost+HPO → evaluate → SHAP) **without any Anthropic API key**:

```bash
pip install -e ".[test]"
pytest -q
```

It asserts ROC-AUC > 0.7 on held-out data and that SHAP returns a ranked feature
list. (matplotlib may print a one-time font-cache message — that is harmless.)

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
2. **Point `deploy_model` at internal infrastructure** (`deploy/backends.py`) —
   your internal model registry + serving cluster; add a Spark batch-scoring
   target for nightly account re-scoring.
3. **Wire `approval_fn`** to your change-management / approval system instead of
   the terminal prompt.
4. **Add drift monitoring + scheduled retraining** — a scheduler that re-runs the
   pipeline on fresh data and watches feature/score drift, with the same
   governance gate on every redeploy.
