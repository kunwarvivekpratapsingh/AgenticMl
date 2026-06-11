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
from ..features import (
    AskFn,
    DatasetSpec,
    FeatureEngine,
    FeatureStore,
    candidate_specs,
    cli_ask,
    discover_features,
)


@dataclass
class AgentContext:
    datasource: DataSource
    store: ArtifactStore
    audit: AuditLog
    settings: Settings
    state: dict[str, Any] = field(default_factory=dict)
    # feature-discovery wiring (defaults preserve existing call sites)
    feature_store: FeatureStore | None = None
    dataset_spec: DatasetSpec | None = None
    ask_fn: AskFn = cli_ask


class ToolExecutor:
    """Dispatches a tool call to its handler. Raises on bad input; the agent
    loop converts exceptions into is_error tool results so Claude can adapt."""

    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.engine = FeatureEngine()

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
        self.ctx.state["columns"] = list(df.columns)
        self.ctx.state["leakage_flagged"] = bool(profile["suspected_leakage"])
        gaps = self.ctx.dataset_spec.gaps(list(df.columns)) if self.ctx.dataset_spec else []
        return {"profile_artifact_id": pid, "raw_artifact_id": raw_id,
                "dataset_semantics_gaps": gaps, **profile}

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

    # -- feature discovery + catalog ------------------------------------------
    def _dataset_spec(self) -> DatasetSpec:
        if self.ctx.dataset_spec is None:
            raise ValueError("no dataset spec configured for this run")
        return self.ctx.dataset_spec

    def _raw_df(self, inp):
        raw_id = inp.get("raw_artifact_id") or self.ctx.state["raw_artifact_id"]
        return self.ctx.store.get(raw_id)

    def _ask_user(self, inp):
        question = inp["question"]
        answer = self.ctx.ask_fn(question, inp)
        field = inp.get("field")
        if field and self.ctx.dataset_spec is not None:
            self.ctx.dataset_spec.set_field(field, answer)
        self.ctx.state.setdefault("elicited", {})[field or question] = answer
        ds = self.ctx.dataset_spec
        return {"answer": answer,
                "dataset_spec": ds.to_dict() if ds else None,
                "remaining_gaps": ds.gaps(self.ctx.state.get("columns", [])) if ds else []}

    def _propose_features(self, inp):
        df = self._raw_df(inp)
        ds = self._dataset_spec()
        cands = candidate_specs(df, ds)
        cid = self.ctx.store.put(
            "feature_candidates", {"specs": cands},
            {"n_candidates": len(cands),
             "sample_names": [s.name for s in cands[:15]]})
        self.ctx.state["candidate_artifact_id"] = cid
        if inp.get("max_features"):
            self.ctx.state["max_features"] = int(inp["max_features"])
        return {"candidate_artifact_id": cid,
                "n_candidates": len(cands),
                "sample_names": [s.name for s in cands[:15]],
                "gaps": ds.gaps(list(df.columns))}

    def _evaluate_features(self, inp):
        df = self._raw_df({})
        ds = self._dataset_spec()
        cid = inp.get("candidate_artifact_id") or self.ctx.state.get("candidate_artifact_id")
        cands = self.ctx.store.get(cid)["specs"] if cid else candidate_specs(df, ds)
        max_features = int(inp.get("max_features", self.ctx.state.get("max_features", 20)))
        corr = float(inp.get("corr_threshold", 0.95))
        obj, summary = discover_features(df, ds, candidates=cands,
                                         max_features=max_features, corr_threshold=corr)
        sid = self.ctx.store.put("feature_selection", obj, summary)
        self.ctx.state["selected_artifact_id"] = sid
        self.ctx.state["feature_eval_summary"] = summary
        if summary["leakage_dropped"]:
            self.ctx.state["leakage_flagged"] = True
        return {"selection_artifact_id": sid, **summary}

    def _materialize_features(self, inp):
        df = self._raw_df({})
        ds = self._dataset_spec()
        sid = inp.get("selected_artifact_id") or self.ctx.state["selected_artifact_id"]
        specs = self.ctx.store.get(sid)["selected_specs"]
        X = self.engine.materialize(df, specs)
        obj = {"X": X, "feature_names": list(X.columns)}
        summary = {"n_features": X.shape[1], "n_rows": X.shape[0],
                   "feature_names": list(X.columns)}
        if ds.target and ds.target in df.columns:
            ts = ds.timestamp if (ds.timestamp and ds.timestamp in df.columns) else None
            y = (df.sort_values(ts).reset_index(drop=True)[ds.target] if ts
                 else df[ds.target].reset_index(drop=True)).astype(int)
            obj["y"] = y
            summary["has_target"] = True
        fid = self.ctx.store.put("feature_set", obj, summary)
        self.ctx.state["feature_artifact_id"] = fid   # ready for train_model
        return {"feature_artifact_id": fid, **summary}

    def _register_features(self, inp):
        if self.ctx.feature_store is None:
            raise ValueError("no feature store configured for this run")
        ds = self._dataset_spec()
        sid = inp.get("selected_artifact_id") or self.ctx.state["selected_artifact_id"]
        sel = self.ctx.store.get(sid)
        scores = sel.get("scores", {})
        mode = self.ctx.state.get("feature_eval_summary", {}).get("mode", "unknown")
        names = set(inp["names"]) if inp.get("names") else None
        owner = inp.get("owner", self.ctx.state.get("owner", "agent"))
        registered = []
        for spec in sel["selected_specs"]:
            if names and spec.name not in names:
                continue
            meta = {
                "owner": owner,
                "role": self.ctx.state.get("role", "ml_engineer"),
                "importance": round(float(scores.get(spec.name, 0.0)), 6),
                "target_relation": mode,
                "lineage": {"datasource": self.ctx.datasource.name,
                            "dataset_spec_digest": ds.digest()},
            }
            rec = self.ctx.feature_store.register(spec, meta)
            registered.append({"name": rec.spec.name, "version": rec.version})
        return {"registered": registered, "count": len(registered),
                "catalog": str(self.ctx.settings.feature_store_dir)}

    def _list_catalog_features(self, inp):
        if self.ctx.feature_store is None:
            raise ValueError("no feature store configured for this run")
        recs = self.ctx.feature_store.search(
            entity=inp.get("entity"), owner=inp.get("owner"),
            primitive=inp.get("primitive"), text=inp.get("text"),
            limit=int(inp.get("limit", 50)))
        return {"count": len(recs), "features": [r.summary() for r in recs]}

    def _get_catalog_feature(self, inp):
        if self.ctx.feature_store is None:
            raise ValueError("no feature store configured for this run")
        rec = self.ctx.feature_store.get(inp["name"], inp.get("version"))
        if rec is None:
            return {"error": f"feature '{inp['name']}' not found", "found": False}
        return {"found": True, "spec": rec.spec.to_dict(), **rec.summary()}
