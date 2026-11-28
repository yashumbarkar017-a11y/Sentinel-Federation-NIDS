import os
import tempfile
import unittest

import numpy as np

from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry
from xai.explainer import XAIExplainer


class _FakeModel:
    n_features_in_ = 3


class XAITests(unittest.TestCase):
    def test_xai_module_can_load(self):
        self.assertTrue(XAIExplainer)

    def test_feature_names_must_match_model_features(self):
        bundle = {
            "classes": [0, 1],
            "client_weights": {1: 1.0},
            "client_models": {1: _FakeModel()},
        }
        with self.assertRaises(ValueError):
            XAIExplainer(bundle, ["a", "b"])

    def test_shap_treeexplainer_and_values(self):
        try:
            import shap
            import xgboost as xgb
        except ImportError:
            self.skipTest("SHAP/XGBoost not installed in the test environment")

        X = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1]], dtype=float)
        y = np.array([0, 1, 0, 1])
        model = xgb.XGBClassifier(
            n_estimators=3, max_depth=2, learning_rate=0.2,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=1, tree_method="hist", random_state=42,
        )
        model.fit(X, y)
        bundle = {
            "classes": [0, 1],
            "client_weights": {1: 1.0},
            "client_models": {1: model},
        }
        explainer = XAIExplainer(bundle, ["a", "b", "c"], background=X)
        values = explainer.shap_values(X[:2])
        self.assertEqual(values.shape, (2, 3, 2))

    def test_top_feature_ranking_and_local_explanation(self):
        try:
            import shap
            import xgboost as xgb
        except ImportError:
            self.skipTest("SHAP/XGBoost not installed in the test environment")

        X = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1]], dtype=float)
        y = np.array([0, 1, 0, 1])
        model = xgb.XGBClassifier(
            n_estimators=3, max_depth=2, learning_rate=0.2,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=1, tree_method="hist", random_state=42,
        )
        model.fit(X, y)
        bundle = {"classes": [0, 1], "client_weights": {1: 1.0}, "client_models": {1: model}}
        explainer = XAIExplainer(bundle, ["a", "b", "c"], background=X, top_features=2)
        ranking = explainer.global_feature_importance(X)
        self.assertEqual(list(ranking["rank"][:3]), [1, 2, 3])
        local = explainer.local_explanation(X[0], reference_X=X)
        self.assertLessEqual(len(local.top_features), 2)
        self.assertTrue(local.human_readable)

    def test_tampered_model_is_not_verified(self):
        with tempfile.TemporaryDirectory() as td:
            chain = Blockchain(path=os.path.join(td, "chain.json"))
            model_path = os.path.join(td, "model.pkl")
            with open(model_path, "wb") as f:
                f.write(b"trusted")
            registry = ModelRegistry(chain)
            registry.register_model(model_path, "global-v1", 1)
            with open(model_path, "ab") as f:
                f.write(b"-tampered")
            self.assertFalse(registry.verify_model(model_path)["verified"])
            self.assertEqual(registry.verify_model(model_path)["status"], "TAMPERED")


if __name__ == "__main__":
    unittest.main()
