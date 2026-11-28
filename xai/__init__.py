"""Explainable AI (SHAP TreeSHAP) integration for the federated XGBoost IDS."""

from .explainer import LocalExplanation, XAIExplainer

__all__ = ["LocalExplanation", "XAIExplainer"]
