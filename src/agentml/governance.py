"""Governance layer — the boundary between "Claude requested a tool" and "the
tool runs". Three checks, in order:

  1. RBAC      — is the acting role allowed to call this tool at all?
  2. Policy    — for GATED tools (deploy), does the model clear the floor?
  3. Approval  — if policy passes, a human authorizes the irreversible action.

This is why we use a manual agentic loop instead of the SDK auto tool-runner:
the deploy step is outward-facing and hard to reverse, so it must be gated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from .config import DeployPolicy


class Permission(str, Enum):
    AUTO = "auto"      # read-only or low-risk; runs automatically
    GATED = "gated"    # hard-to-reverse / outward-facing; needs approval


TOOL_PERMISSIONS: dict[str, Permission] = {
    "profile_dataset": Permission.AUTO,
    "engineer_features": Permission.AUTO,
    "train_model": Permission.AUTO,
    "evaluate_model": Permission.AUTO,
    "explain_model": Permission.AUTO,
    "query_artifact": Permission.AUTO,
    "deploy_model": Permission.GATED,
    # feature discovery + catalog
    "ask_user": Permission.AUTO,
    "propose_features": Permission.AUTO,
    "evaluate_features": Permission.AUTO,
    "materialize_features": Permission.AUTO,
    "register_features": Permission.GATED,   # publishes to shared cross-run catalog
    "list_catalog_features": Permission.AUTO,
    "get_catalog_feature": Permission.AUTO,
}

# Tools a feature engineer may use — feature work, but NOT train/deploy.
_FEATURE_TOOLS = {
    "profile_dataset", "ask_user", "propose_features", "evaluate_features",
    "materialize_features", "register_features", "list_catalog_features",
    "get_catalog_feature", "query_artifact",
}

# RBAC — which roles may invoke which tools.
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "ml_engineer": set(TOOL_PERMISSIONS),                       # everything
    "feature_engineer": set(_FEATURE_TOOLS),                    # features only
    "analyst": {"profile_dataset", "evaluate_model", "explain_model",
                "query_artifact", "list_catalog_features", "get_catalog_feature"},
}


@dataclass
class Decision:
    allowed: bool
    reason: str = ""
    requires_human: bool = False


def cli_approval(tool: str, tool_input: dict[str, Any], context: str) -> bool:
    """Default human-in-the-loop approver: prompt on the terminal."""
    print("\n" + "=" * 60)
    print(f"APPROVAL REQUIRED — tool `{tool}`")
    print(f"context: {context}")
    print(f"inputs : {tool_input}")
    resp = input("Approve this action? [y/N] ").strip().lower()
    return resp in {"y", "yes"}


class Governor:
    def __init__(self, role: str, policy: DeployPolicy,
                 approval_fn: Callable[[str, dict, str], bool] = cli_approval):
        if role not in ROLE_PERMISSIONS:
            raise ValueError(f"unknown role: {role}")
        self.role = role
        self.policy = policy
        self.approval_fn = approval_fn

    def check_rbac(self, tool: str) -> Decision:
        if tool not in TOOL_PERMISSIONS:
            return Decision(False, f"unknown tool: {tool}")
        if tool not in ROLE_PERMISSIONS[self.role]:
            return Decision(False, f"role '{self.role}' is not permitted to call {tool}")
        return Decision(True)

    def check_deploy_policy(self, state: dict[str, Any]) -> Decision:
        """Policy floor for deployment, evaluated from pipeline state."""
        metrics = state.get("eval_metrics")
        if not metrics:
            return Decision(False, "cannot deploy: model has not been evaluated yet")
        pr_auc = metrics.get("pr_auc", 0.0)
        if pr_auc < self.policy.min_pr_auc:
            return Decision(False, f"cannot deploy: PR-AUC {pr_auc} < floor {self.policy.min_pr_auc}")
        if self.policy.require_shap and not state.get("shap_done"):
            return Decision(False, "cannot deploy: SHAP explainability not generated (required)")
        if self.policy.forbid_leakage and state.get("leakage_flagged"):
            return Decision(False, "cannot deploy: profiling flagged target leakage")
        return Decision(True, requires_human=True)

    def check_register_policy(self, state: dict[str, Any]) -> Decision:
        """Policy floor for publishing features to the durable catalog."""
        if not state.get("selected_artifact_id"):
            return Decision(False, "cannot register: no features selected yet (run evaluate_features)")
        if self.policy.forbid_leakage and state.get("leakage_flagged"):
            return Decision(False, "cannot register: leakage was flagged for these features")
        return Decision(True, requires_human=True)

    def authorize(self, tool: str, tool_input: dict[str, Any], state: dict[str, Any]) -> Decision:
        rbac = self.check_rbac(tool)
        if not rbac.allowed:
            return rbac
        if TOOL_PERMISSIONS[tool] is Permission.AUTO:
            return Decision(True)

        # GATED: policy pre-check, then human approval. Branch per gated tool.
        if tool == "register_features":
            policy = self.check_register_policy(state)
            n = len(state.get("feature_eval_summary", {}).get("ranked", []))
            ctx = f"publish {n} discovered features to the durable catalog"
        else:  # deploy_model
            policy = self.check_deploy_policy(state)
            m = state.get("eval_metrics", {})
            ctx = f"PR-AUC={m.get('pr_auc')}, recall={m.get('recall')}, SHAP=ready"
        if not policy.allowed:
            return policy
        if self.approval_fn(tool, tool_input, ctx):
            return Decision(True, reason="human approved")
        return Decision(False, reason="human rejected")
