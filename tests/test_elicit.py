"""Elicitation: gap detection, the auto_ask callback, and the ask_user handler
filling dataset semantics without stdin."""

from __future__ import annotations

from agentml.artifacts import ArtifactStore
from agentml.audit import AuditLog
from agentml.config import Settings
from agentml.data.sources import SyntheticSource
from agentml.features import DatasetSpec, auto_ask
from agentml.tools import AgentContext, ToolExecutor


def test_gaps_detects_unresolved_fields():
    ds = DatasetSpec()  # nothing set
    gaps = {g["field"] for g in ds.gaps(["account_id", "timestamp", "is_fraud"])}
    assert gaps == {"entity_key", "timestamp", "target"}

    ds2 = DatasetSpec(entity_key="account_id", timestamp="timestamp", target="is_fraud")
    assert ds2.gaps(["account_id", "timestamp", "is_fraud"]) == []


def test_auto_ask_resolves_by_field():
    ask = auto_ask({"entity_key": "account_id"})
    assert ask("which column is the entity?", {"field": "entity_key"}) == "account_id"
    assert ask("unknown?", {"field": "target"}) == ""


def test_ask_user_handler_fills_dataset_spec(tmp_path):
    ctx = AgentContext(
        datasource=SyntheticSource(n_rows=100),
        store=ArtifactStore(tmp_path), audit=AuditLog(tmp_path), settings=Settings(),
        dataset_spec=DatasetSpec(),
        ask_fn=auto_ask({"timestamp": "timestamp"}),
    )
    ex = ToolExecutor(ctx)
    out = ex.dispatch("ask_user", {"question": "which column is the event time?",
                                   "field": "timestamp"})
    assert out["answer"] == "timestamp"
    assert ctx.dataset_spec.timestamp == "timestamp"
