"""Tool schemas — the agent's action space. Claude only ever sees these JSON
schemas; the handlers (see executor.py) run inside the harness.

The list is FROZEN — order is stable so it forms part of the cached prefix
alongside the system prompt.
"""

from __future__ import annotations

from typing import Any

# --- Tool schemas (FROZEN — order is stable for prompt caching) --------------
TOOLS: list[dict[str, Any]] = [
    {
        "name": "profile_dataset",
        "description": "Load the dataset and profile it: schema, dtypes, missingness, "
                       "class imbalance (fraud rate), and a target-leakage scan. Run this first.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "engineer_features",
        "description": "Derive fraud-relevant features (velocity, amount-vs-history ratio, "
                       "recency, merchant frequency) from the raw data and register a feature set.",
        "input_schema": {
            "type": "object",
            "properties": {
                "raw_artifact_id": {"type": "string",
                    "description": "Optional; omit to use the dataset from profiling."},
            },
        },
    },
    {
        "name": "train_model",
        "description": "Train an XGBoost classifier with hyperparameter search, optimizing "
                       "PR-AUC (average precision) for the imbalanced fraud target.",
        "input_schema": {
            "type": "object",
            "properties": {
                "feature_artifact_id": {"type": "string",
                    "description": "Optional; omit to use the latest feature set."},
            },
        },
    },
    {
        "name": "evaluate_model",
        "description": "Evaluate the trained model: PR-AUC, ROC-AUC, confusion matrix at a "
                       "threshold, precision@top-1%, and KS statistic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "model_artifact_id": {"type": "string", "description": "Optional; latest if omitted."},
                "threshold": {"type": "number", "description": "Decision threshold (default 0.5)."},
            },
        },
    },
    {
        "name": "explain_model",
        "description": "Generate SHAP attributions (global importance + sample local explanations). "
                       "Required before deployment so declines are explainable.",
        "input_schema": {
            "type": "object",
            "properties": {
                "model_artifact_id": {"type": "string", "description": "Optional; latest if omitted."},
            },
        },
    },
    {
        "name": "deploy_model",
        "description": "Deploy the model (register to the model registry + stand up a real-time "
                       "scoring endpoint). GATED: requires passing the policy floor AND human approval.",
        "input_schema": {
            "type": "object",
            "properties": {
                "model_artifact_id": {"type": "string", "description": "Optional; latest if omitted."},
                "model_name": {"type": "string", "description": "Name to register under."},
            },
        },
    },
    {
        "name": "query_artifact",
        "description": "Re-read the stored summary of any prior artifact by id, without re-running a step.",
        "input_schema": {
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}},
            "required": ["artifact_id"],
        },
    },
]
