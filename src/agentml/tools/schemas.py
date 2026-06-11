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
    # --- feature discovery + catalog (appended at END to limit cache churn) ---
    {
        "name": "ask_user",
        "description": "Ask the user for a required detail you cannot infer (e.g. which column is "
                       "the entity/account key, the event timestamp, or the target label; domain "
                       "context). Use this to resolve dataset-semantics gaps BEFORE proposing features.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question to ask the user."},
                "field": {"type": "string", "enum": ["entity_key", "timestamp", "target"],
                          "description": "If the answer resolves a dataset-semantics field, name it."},
                "options": {"type": "array", "items": {"type": "string"},
                            "description": "Optional suggested answers (e.g. candidate columns)."},
                "context": {"type": "string", "description": "Optional context for the user."},
            },
            "required": ["question"],
        },
    },
    {
        "name": "propose_features",
        "description": "Enumerate candidate feature specifications from the profiled dataset and the "
                       "known dataset semantics. Returns candidate names plus any unresolved semantics "
                       "gaps. Resolve gaps with ask_user first for the richest candidate set.",
        "input_schema": {
            "type": "object",
            "properties": {
                "raw_artifact_id": {"type": "string", "description": "Optional; latest dataset if omitted."},
                "max_features": {"type": "integer", "description": "Optional cap on selection later."},
            },
        },
    },
    {
        "name": "evaluate_features",
        "description": "Score, rank and prune the candidate features and select a strong, non-redundant "
                       "set. Supervised (target present): rank by importance vs target, drop leakers, "
                       "prune correlated. Unsupervised: rank by variance x coverage, prune redundancy.",
        "input_schema": {
            "type": "object",
            "properties": {
                "candidate_artifact_id": {"type": "string", "description": "Optional; latest candidates if omitted."},
                "max_features": {"type": "integer", "description": "Max features to select (default 20)."},
                "corr_threshold": {"type": "number", "description": "Redundancy correlation cutoff (default 0.95)."},
            },
        },
    },
    {
        "name": "materialize_features",
        "description": "Materialize the selected (or candidate) feature specs into a model-ready feature "
                       "set (X, y) registered for training. Use after evaluate_features to hand the "
                       "discovered features to train_model.",
        "input_schema": {
            "type": "object",
            "properties": {
                "selected_artifact_id": {"type": "string", "description": "Optional; latest selection if omitted."},
            },
        },
    },
    {
        "name": "register_features",
        "description": "Publish the selected features (definitions + importance/lineage metadata) to the "
                       "durable feature catalog so data scientists can browse and reuse them in future "
                       "work. GATED: mutates the shared cross-run catalog and requires approval.",
        "input_schema": {
            "type": "object",
            "properties": {
                "selected_artifact_id": {"type": "string", "description": "Optional; latest selection if omitted."},
                "names": {"type": "array", "items": {"type": "string"},
                          "description": "Optional subset of feature names to publish (default: all selected)."},
                "owner": {"type": "string", "description": "Owner to record (e.g. team or user)."},
            },
        },
    },
    {
        "name": "list_catalog_features",
        "description": "Browse the durable feature catalog (features published by prior runs/scientists). "
                       "Filter by entity, owner, primitive, text, or minimum importance.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string"},
                "owner": {"type": "string"},
                "primitive": {"type": "string"},
                "text": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_catalog_feature",
        "description": "Get one catalog feature's full definition (spec) and metadata by name (and optional version).",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "integer"},
            },
            "required": ["name"],
        },
    },
]
