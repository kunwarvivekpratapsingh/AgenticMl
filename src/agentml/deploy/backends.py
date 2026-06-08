"""Deployment backend for `deploy_model`. Pluggable on purpose: the agent calls
`deploy_model(target=...)` and this module decides what "deploy" physically
means. For the scaffold we (a) register the model to a local MLflow registry for
versioning/rollback, and (b) generate a FastAPI scoring service for real-time
scoring. In your Visa environment you replace the bodies here (internal registry,
serving cluster, Spark batch job) — the agent code does not change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

SERVE_TEMPLATE = '''\
"""Auto-generated real-time scoring service for model `{model_name}`.
Run:  uvicorn {module}:app --port 8000
Score: POST /score  {{"amount":..,"is_foreign":..,"hour":..,"acct_txn_idx":..,
                      "amount_ratio":..,"time_since_last":..,"merchant_freq":..}}
"""
import joblib, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

_model = joblib.load(r"{model_path}")
_features = {feature_names}

class Txn(BaseModel):
    amount: float; is_foreign: int; hour: int; acct_txn_idx: float
    amount_ratio: float; time_since_last: float; merchant_freq: float

app = FastAPI(title="fraud-scorer:{model_name}")

@app.post("/score")
def score(txn: Txn):
    row = np.array([[getattr(txn, f) for f in _features]])
    p = float(_model.predict_proba(row)[0, 1])
    return {{"fraud_probability": p, "model": "{model_name}"}}
'''


def deploy(model_obj: dict[str, Any], *, model_name: str, deploy_dir: Path,
           eval_metrics: dict[str, Any]) -> dict[str, Any]:
    target_dir = deploy_dir / model_name
    target_dir.mkdir(parents=True, exist_ok=True)
    model = model_obj["model"]
    feats = model_obj["feature_names"]

    # 1. Persist the model artifact
    model_path = target_dir / "model.joblib"
    joblib.dump(model, model_path)
    (target_dir / "feature_names.json").write_text(json.dumps(feats))

    # 2. Register to MLflow (versioning / staging / rollback). Degrade gracefully.
    registry = {"backend": "none"}
    try:
        import mlflow
        import mlflow.xgboost

        mlflow.set_tracking_uri((deploy_dir / "mlruns").resolve().as_uri())
        mlflow.set_experiment("fraud-scoring")
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_metrics({k: v for k, v in eval_metrics.items()
                                if isinstance(v, (int, float))})
            mlflow.xgboost.log_model(model, name="model",
                                     registered_model_name="fraud_scorer")
            registry = {"backend": "mlflow", "run_id": run.info.run_id,
                        "registered_model": "fraud_scorer"}
    except Exception as e:  # mlflow not installed / not configured
        registry = {"backend": "joblib_only", "error": str(e)}

    # 3. Generate a real-time FastAPI scoring service
    module = f"serve_{model_name}"
    serve_path = deploy_dir / f"{module}.py"
    serve_path.write_text(SERVE_TEMPLATE.format(
        model_name=model_name, module=module,
        model_path=str(model_path.resolve()), feature_names=feats,
    ))

    return {
        "model_name": model_name,
        "model_path": str(model_path),
        "registry": registry,
        "serving": {
            "type": "fastapi-realtime",
            "app_file": str(serve_path),
            "run_command": f"uvicorn {module}:app --port 8000",
            "endpoint": "POST /score",
        },
        "status": "deployed",
    }
