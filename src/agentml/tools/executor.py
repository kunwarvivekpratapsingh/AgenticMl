"""Tool handlers — your real logic behind the schemas.

The handlers run inside your harness, write full outputs to the artifact store,
and return COMPACT summaries so the context window stays lean. Artifact-id params
are optional — handlers fall back to the latest item in pipeline state, so the
agent can chain stages naturally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import ml
from ..artifacts import ArtifactStore
from ..audit import AuditLog
from ..config import Settings
from ..data.sources import DataSource
from ..deploy import backends as deploy_mod


@dataclass
class AgentContext:
    datasource: DataSource
    store: ArtifactStore
    audit: AuditLog
    settings: Settings
    state: dict[str, Any] = field(default_factory=dict)


class ToolExecutor:
    """Dispatches a tool call to its handler. Raises on bad input; the agent
    loop converts exceptions into is_error tool results so Claude can adapt."""

    def __init__(self, ctx: AgentContext):
        self.ctx = ctx

    def dispatch(self, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise ValueError(f"no handler for tool {name}")
        return handler(tool_input)

    # -- handlers -------------------------------------------------------------
    def _profile_dataset(self, _inp):
        df = self.ctx.datasource.read()
        raw_id = self.ctx.store.put("raw_data", df,
                                    {"rows": len(df), "columns": list(df.columns)})
        profile = ml.build_profile(df)
        pid = self.ctx.store.put("dataset_profile", profile, profile)
        self.ctx.state["raw_artifact_id"] = raw_id
        self.ctx.state["leakage_flagged"] = bool(profile["suspected_leakage"])
        return {"profile_artifact_id": pid, "raw_artifact_id": raw_id, **profile}

    def _engineer_features(self, inp):
        raw_id = inp.get("raw_artifact_id") or self.ctx.state["raw_artifact_id"]
        df = self.ctx.store.get(raw_id)
        obj, summary = ml.build_features(df)
        fid = self.ctx.store.put("feature_set", obj, summary)
        self.ctx.state["feature_artifact_id"] = fid
        return {"feature_artifact_id": fid, **summary}

    def _train_model(self, inp):
        fid = inp.get("feature_artifact_id") or self.ctx.state["feature_artifact_id"]
        obj, summary = ml.train_xgb(self.ctx.store.get(fid))
        mid = self.ctx.store.put("model", obj, summary)
        self.ctx.state["model_artifact_id"] = mid
        return {"model_artifact_id": mid, **summary}

    def _evaluate_model(self, inp):
        mid = inp.get("model_artifact_id") or self.ctx.state["model_artifact_id"]
        metrics = ml.evaluate(self.ctx.store.get(mid), float(inp.get("threshold", 0.5)))
        eid = self.ctx.store.put("evaluation", metrics, metrics)
        self.ctx.state["eval_metrics"] = metrics
        return {"evaluation_artifact_id": eid, **metrics}

    def _explain_model(self, inp):
        mid = inp.get("model_artifact_id") or self.ctx.state["model_artifact_id"]
        obj, summary = ml.explain(self.ctx.store.get(mid))
        sid = self.ctx.store.put("shap", obj, summary)
        self.ctx.state["shap_done"] = True
        return {"shap_artifact_id": sid, **summary}

    def _deploy_model(self, inp):
        mid = inp.get("model_artifact_id") or self.ctx.state["model_artifact_id"]
        name = inp.get("model_name", "fraud_scorer_v1")
        result = deploy_mod.deploy(
            self.ctx.store.get(mid), model_name=name,
            deploy_dir=Path(self.ctx.settings.deploy_dir),
            eval_metrics=self.ctx.state.get("eval_metrics", {}),
        )
        self.ctx.state["deployed"] = result
        return result

    def _query_artifact(self, inp):
        return {"summary": self.ctx.store.summary(inp["artifact_id"])}
