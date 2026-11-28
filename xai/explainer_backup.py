"""
xai/explainer.py
================

Robust SHAP/XAI layer for the persisted federated XGBoost ensemble.

Architecture:

    Client XGBoost models
            |
            v
    weighted probability ensemble
            |
            +----------------------+
            |                      |
            v                      v
       prediction             TreeSHAP/XAI
                                   |
                         +---------+---------+
                         |         |         |
                         v         v         v
                       Global    Class      Local
                       XAI       XAI       XAI

Important:
- Client models are explained independently.
- SHAP values are combined using the same federated client weights.
- Model prediction remains probability-weighted.
- SHAP output from multiple SHAP versions is normalized to:
      [samples, features, classes]
- No client training data is written to disk by this module.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def _require_shap():
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "\nSHAP is not installed.\n"
            "Run:\n"
            "    pip install shap\n"
            "or:\n"
            "    pip install -r requirements.txt\n"
        ) from exc

    return shap


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LocalExplanation:
    prediction: Any
    confidence: float
    predicted_class_index: int

    positive_features: List[Dict[str, Any]]
    negative_features: List[Dict[str, Any]]
    top_features: List[Dict[str, Any]]

    human_readable: str


# ---------------------------------------------------------------------------
# Main XAI class
# ---------------------------------------------------------------------------

class XAIExplainer:
    """
    SHAP explainer for a weighted federated XGBoost ensemble.
    """

    def __init__(
        self,
        model_bundle: Mapping[str, Any],
        feature_names: Sequence[str],
        background: Optional[np.ndarray] = None,
        top_features: int = config.XAI_TOP_FEATURES,
    ) -> None:

        self.model_bundle = model_bundle
        self.feature_names = list(feature_names)

        if not self.feature_names:
            raise ValueError("XAI received no feature names.")

        # ---------------------------------------------------------------
        # Classes
        # ---------------------------------------------------------------

        if "classes" not in model_bundle:
            raise KeyError(
                "Model bundle does not contain 'classes'. "
                "Available keys: "
                f"{list(model_bundle.keys())}"
            )

        self.classes = np.asarray(model_bundle["classes"])

        if self.classes.size == 0:
            raise ValueError("Model bundle contains zero classes.")

        # ---------------------------------------------------------------
        # Client models
        # ---------------------------------------------------------------

        raw_models = (
            model_bundle.get("client_models")
            or model_bundle.get("models")
            or model_bundle.get("boosters")
        )

        if raw_models is None:
            raise KeyError(
                "Could not find client models in model bundle. "
                "Expected one of: client_models, models, boosters."
            )

        self.client_models = self._normalize_models(raw_models)

        if not self.client_models:
            raise ValueError("No client models found in model bundle.")

        # ---------------------------------------------------------------
        # Client weights
        # ---------------------------------------------------------------

        raw_weights = (
            model_bundle.get("client_weights")
            or model_bundle.get("weights")
        )

        if raw_weights is None:
            raise KeyError(
                "Could not find client weights in model bundle. "
                "Expected 'client_weights' or 'weights'."
            )

        self.client_weights = self._normalize_weights(raw_weights)

        self.top_features = max(1, int(top_features))

        # ---------------------------------------------------------------
        # Background
        # ---------------------------------------------------------------

        self.background = None

        if background is not None and len(background) > 0:
            self.background = np.asarray(
                background,
                dtype=np.float64,
            )

        # One TreeExplainer per client.
        self._explainers: Dict[int, Any] = {}

        # Diagnostic information.
        self.explainer_backend: Dict[int, str] = {}

        # Validate everything before doing expensive SHAP operations.
        self._validate_bundle()
        self._validate_feature_count()

    # ------------------------------------------------------------------
    # Bundle normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_models(raw_models: Any) -> Dict[int, Any]:

        if isinstance(raw_models, Mapping):

            result = {}

            for key, model in raw_models.items():
                result[int(key)] = model

            return result

        if isinstance(raw_models, (list, tuple)):

            return {
                index + 1: model
                for index, model in enumerate(raw_models)
            }

        raise TypeError(
            "Unsupported client model container: "
            f"{type(raw_models).__name__}"
        )

    @staticmethod
    def _normalize_weights(raw_weights: Any) -> Dict[int, float]:

        if isinstance(raw_weights, Mapping):

            weights = {
                int(key): float(value)
                for key, value in raw_weights.items()
            }

        elif isinstance(raw_weights, (list, tuple, np.ndarray)):

            weights = {
                index + 1: float(value)
                for index, value in enumerate(raw_weights)
            }

        else:

            raise TypeError(
                "Unsupported client weight container: "
                f"{type(raw_weights).__name__}"
            )

        positive = {
            key: value
            for key, value in weights.items()
            if np.isfinite(value) and value > 0
        }

        if not positive:
            raise ValueError(
                "All client weights are zero, negative, or invalid."
            )

        total = sum(positive.values())

        return {
            key: value / total
            for key, value in positive.items()
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_bundle(self) -> None:

        model_ids = set(self.client_models.keys())
        weight_ids = set(self.client_weights.keys())

        missing_weights = model_ids - weight_ids

        if missing_weights:
            warnings.warn(
                "No positive weight found for client models: "
                f"{sorted(missing_weights)}. "
                "Those models will not contribute to XAI."
            )

        usable_models = model_ids & weight_ids

        if not usable_models:
            raise ValueError(
                "No client model has a valid positive ensemble weight."
            )

        if len(self.classes) < 1:
            raise ValueError("No classes found in model bundle.")

    def _validate_feature_count(self) -> None:

        expected = len(self.feature_names)

        for client_id, model in self.client_models.items():

            # sklearn/XGBClassifier
            n_features = getattr(
                model,
                "n_features_in_",
                None,
            )

            if n_features is not None:

                if int(n_features) != expected:

                    raise ValueError(
                        f"Feature mismatch for client {client_id}: "
                        f"model expects {n_features}, "
                        f"XAI received {expected}."
                    )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_background_frame(
        cls,
        model_bundle: Mapping[str, Any],
        feature_names: Sequence[str],
        X_reference: np.ndarray,
        top_features: int = config.XAI_TOP_FEATURES,
    ) -> "XAIExplainer":

        X_reference = np.asarray(
            X_reference,
            dtype=np.float64,
        )

        if X_reference.ndim != 2:
            raise ValueError(
                "X_reference must be a 2-dimensional matrix."
            )

        n = min(
            int(config.XAI_BACKGROUND_SAMPLES),
            len(X_reference),
        )

        if n <= 0:

            background = None

        elif n == len(X_reference):

            background = X_reference.copy()

        else:

            rng = np.random.default_rng(
                config.RANDOM_SEED
            )

            indices = rng.choice(
                len(X_reference),
                size=n,
                replace=False,
            )

            background = X_reference[indices]

        return cls(
            model_bundle=model_bundle,
            feature_names=feature_names,
            background=background,
            top_features=top_features,
        )

    # ------------------------------------------------------------------
    # Model unwrapping
    # ------------------------------------------------------------------

    @staticmethod
    def _unwrap_model(model: Any) -> Any:

        """
        Handles common wrappers:

            XGBClassifier
            custom wrapper.booster_estimator
            wrapper.model
            wrapper.clf
            wrapper.estimator
            raw Booster
        """

        # Do NOT unwrap an XGBClassifier into Booster if TreeExplainer
        # can directly consume the classifier.

        class_name = type(model).__name__

        if class_name in {
            "XGBClassifier",
            "XGBRegressor",
            "Booster",
        }:
            return model

        for attribute in (
            "booster_estimator",
            "model",
            "clf",
            "estimator",
            "booster_",
        ):

            value = getattr(
                model,
                attribute,
                None,
            )

            if value is not None and not isinstance(value, str):

                nested_class = type(value).__name__

                if nested_class in {
                    "XGBClassifier",
                    "XGBRegressor",
                    "Booster",
                }:

                    return value

        return model

    # ------------------------------------------------------------------
    # TreeSHAP creation
    # ------------------------------------------------------------------

    def _get_tree_explainer(self, client_id: int, force_tree_path: bool = False):
        shap = _require_shap()

        cache_key = (int(client_id), "tree_path" if force_tree_path else "auto")

        if not hasattr(self, "_explainer_cache"):
            self._explainer_cache = {}

        if cache_key in self._explainer_cache:
            return self._explainer_cache[cache_key]

        original_model = self.client_models[client_id]
        model = self._unwrap_model(original_model)
        errors = []

        if force_tree_path:
            try:
                explainer = shap.TreeExplainer(
                    model,
                    feature_perturbation="tree_path_dependent",
                )
                self._explainer_cache[cache_key] = explainer
                self._explainers[client_id] = explainer
                self.explainer_backend[client_id] = (
                    "TreeExplainer/tree_path_dependent"
                )
                return explainer
            except Exception as exc:
                errors.append(
                    "tree_path_dependent: "
                    f"{type(exc).__name__}: {exc}"
                )

        if not force_tree_path and self.background is not None:
            try:
                explainer = shap.TreeExplainer(
                    model,
                    data=self.background,
                    feature_perturbation="interventional",
                )
                self._explainer_cache[cache_key] = explainer
                self._explainers[client_id] = explainer
                self.explainer_backend[client_id] = (
                    "TreeExplainer/interventional"
                )
                return explainer
            except Exception as exc:
                errors.append(
                    "interventional: "
                    f"{type(exc).__name__}: {exc}"
                )

        try:
            explainer = shap.TreeExplainer(
                model,
                feature_perturbation="tree_path_dependent",
            )
            self._explainer_cache[cache_key] = explainer
            self._explainers[client_id] = explainer
            self.explainer_backend[client_id] = (
                "TreeExplainer/tree_path_dependent"
            )
            return explainer
        except Exception as exc:
            errors.append(
                "tree_path_dependent: "
                f"{type(exc).__name__}: {exc}"
            )

        raise RuntimeError(
            "\nSHAP TreeExplainer could not initialize for "
            f"client {client_id}.\n\n"
            f"Model type: {type(model).__name__}\n"
            f"SHAP version: {getattr(shap, '__version__', 'unknown')}\n\n"
            "Attempts:\n"
            + "\n".join(errors)
        )

    # ------------------------------------------------------------------
    # SHAP output normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _as_class_array(
        values: Any,
        n_samples: int,
        n_features: int,
        n_classes: int,
    ) -> np.ndarray:

        """
        Normalize SHAP outputs to:

            [samples, features, classes]

        Supports common SHAP formats:

        1. list[class] -> [samples, features]
        2. [samples, features]
        3. [samples, features, classes]
        4. [samples, classes, features]
        """

        # --------------------------------------------------------------
        # SHAP old multiclass format:
        #
        # [
        #   class0 -> [samples, features],
        #   class1 -> [samples, features],
        #   ...
        # ]
        # --------------------------------------------------------------

        if isinstance(values, list):

            arrays = [
                np.asarray(v, dtype=np.float64)
                for v in values
            ]

            if len(arrays) == n_classes:

                for arr in arrays:

                    if arr.shape != (
                        n_samples,
                        n_features,
                    ):

                        raise ValueError(
                            "SHAP class array has unexpected shape: "
                            f"{arr.shape}"
                        )

                return np.stack(
                    arrays,
                    axis=-1,
                )

        # --------------------------------------------------------------
        # ndarray formats
        # --------------------------------------------------------------

        arr = np.asarray(
            values,
            dtype=np.float64,
        )

        # [samples, features, classes]
        if arr.ndim == 3:

            if arr.shape == (
                n_samples,
                n_features,
                n_classes,
            ):

                return arr

            # [samples, classes, features]
            if arr.shape == (
                n_samples,
                n_classes,
                n_features,
            ):

                return np.transpose(
                    arr,
                    (0, 2, 1),
                )

        # --------------------------------------------------------------
        # Binary/single-output SHAP
        # --------------------------------------------------------------

        if arr.ndim == 2:

            if arr.shape == (
                n_samples,
                n_features,
            ):

                if n_classes == 1:

                    return arr[..., None]

                if n_classes == 2:

                    # For binary classifiers TreeSHAP can return only
                    # the positive-class contribution.
                    return np.stack(
                        [-arr, arr],
                        axis=-1,
                    )

        raise ValueError(
            "\nUnsupported SHAP output.\n"
            f"Type       : {type(values).__name__}\n"
            f"Shape      : {getattr(arr, 'shape', None)}\n"
            f"Samples    : {n_samples}\n"
            f"Features   : {n_features}\n"
            f"Classes    : {n_classes}\n"
            "\nExpected:\n"
            "  [samples, features]\n"
            "  [samples, features, classes]\n"
            "  list[class] of [samples, features]\n"
        )

    # ------------------------------------------------------------------
    # SHAP values
    # ------------------------------------------------------------------

    def shap_values(
        self,
        X: np.ndarray,
    ) -> np.ndarray:

        """
        Calculate weighted federated TreeSHAP values.

        Returns:
            [samples, features, classes]

        If SHAP 0.52 encounters an XGBoost categorical split, retry with
        TreeSHAP's tree_path_dependent backend.
        """

        X = np.asarray(
            X,
            dtype=np.float64,
        )

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError(
                "X must be 1D or 2D."
            )

        n_samples = len(X)
        n_features = X.shape[1]
        n_classes = len(self.classes)

        if n_features != len(self.feature_names):
            raise ValueError(
                f"X has {n_features} features but "
                f"XAI expects {len(self.feature_names)}."
            )

        combined = np.zeros(
            (
                n_samples,
                n_features,
                n_classes,
            ),
            dtype=np.float64,
        )

        total_weight = 0.0

        for client_id, model in self.client_models.items():

            weight = float(
                self.client_weights.get(
                    int(client_id),
                    0.0,
                )
            )

            if weight <= 0:
                continue

            explainer = self._get_tree_explainer(
                int(client_id)
            )

            try:
                values = explainer.shap_values(X)

            except Exception as first_exc:
                error_text = str(first_exc).lower()

                categorical_error = (
                    "categorical split" in error_text
                    or (
                        "categorical" in error_text
                        and "not supported" in error_text
                    )
                )

                if not categorical_error:
                    raise RuntimeError(
                        "\nSHAP calculation failed.\n"
                        f"Client     : {client_id}\n"
                        f"Model      : {type(model).__name__}\n"
                        f"X shape    : {X.shape}\n"
                        f"SHAP       : "
                        f"{getattr(_require_shap(), '__version__', 'unknown')}\n"
                        f"Backend    : "
                        f"{self.explainer_backend.get(int(client_id), 'unknown')}\n"
                        f"Error      : {type(first_exc).__name__}: "
                        f"{first_exc}\n"
                    ) from first_exc

                try:
                    explainer = self._get_tree_explainer(
                        int(client_id),
                        force_tree_path=True,
                    )
                    values = explainer.shap_values(X)

                except Exception as fallback_exc:
                    raise RuntimeError(
                        "\nSHAP calculation failed even after "
                        "tree_path_dependent fallback.\n"
                        f"Client     : {client_id}\n"
                        f"Model      : {type(model).__name__}\n"
                        f"X shape    : {X.shape}\n"
                        f"SHAP       : "
                        f"{getattr(_require_shap(), '__version__', 'unknown')}\n"
                        f"Initial    : {type(first_exc).__name__}: "
                        f"{first_exc}\n"
                        f"Fallback   : {type(fallback_exc).__name__}: "
                        f"{fallback_exc}\n"
                    ) from fallback_exc

            normalized = self._as_class_array(
                values,
                n_samples,
                n_features,
                n_classes,
            )

            combined += weight * normalized
            total_weight += weight

        if total_weight <= 0:
            raise ValueError(
                "No positively weighted client models "
                "are available for SHAP."
            )

        return combined / total_weight

    # ------------------------------------------------------------------
    # Global importance
    # ------------------------------------------------------------------

    def global_feature_importance(
        self,
        X: np.ndarray,
    ) -> pd.DataFrame:

        values = self.shap_values(X)

        importance = np.mean(
            np.abs(values),
            axis=(0, 2),
        )

        order = np.argsort(
            importance
        )[::-1]

        return pd.DataFrame(
            {
                "feature": np.asarray(
                    self.feature_names
                )[order],

                "mean_abs_shap": importance[
                    order
                ],

                "rank": np.arange(
                    1,
                    len(order) + 1,
                ),
            }
        )

    # ------------------------------------------------------------------
    # Class-wise importance
    # ------------------------------------------------------------------

    def class_feature_importance(
        self,
        X: np.ndarray,
        class_index: Optional[int] = None,
    ) -> Dict[Any, pd.DataFrame]:

        values = self.shap_values(X)

        if class_index is not None:

            indices = [int(class_index)]

        else:

            indices = list(
                range(len(self.classes))
            )

        result = {}

        for idx in indices:

            if idx < 0 or idx >= len(self.classes):

                raise IndexError(
                    f"Class index out of range: {idx}"
                )

            importance = np.mean(
                np.abs(values[:, :, idx]),
                axis=0,
            )

            order = np.argsort(
                importance
            )[::-1]

            label = self.classes[idx]

            if hasattr(label, "item"):
                label = label.item()

            result[label] = pd.DataFrame(
                {
                    "feature": np.asarray(
                        self.feature_names
                    )[order],

                    "mean_abs_shap": importance[
                        order
                    ],

                    "rank": np.arange(
                        1,
                        len(order) + 1,
                    ),
                }
            )

        return result

    # ------------------------------------------------------------------
    # Federated prediction
    # ------------------------------------------------------------------

    def predict_proba(
        self,
        X: np.ndarray,
    ) -> np.ndarray:

        X = np.asarray(
            X,
            dtype=np.float64,
        )

        if X.ndim == 1:
            X = X.reshape(1, -1)

        total = None
        total_weight = 0.0

        for client_id, model in self.client_models.items():

            weight = float(
                self.client_weights.get(
                    int(client_id),
                    0.0,
                )
            )

            if weight <= 0:
                continue

            try:

                probabilities = np.asarray(
                    model.predict_proba(X),
                    dtype=np.float64,
                )

            except Exception as exc:

                raise RuntimeError(
                    f"Prediction failed for client {client_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            if probabilities.ndim != 2:

                raise ValueError(
                    f"Client {client_id} predict_proba returned "
                    f"shape {probabilities.shape}, expected 2D."
                )

            if probabilities.shape[1] != len(self.classes):

                raise ValueError(
                    f"Client {client_id} returned "
                    f"{probabilities.shape[1]} classes, "
                    f"expected {len(self.classes)}."
                )

            weighted = weight * probabilities

            if total is None:
                total = weighted
            else:
                total += weighted

            total_weight += weight

        if total is None or total_weight <= 0:

            raise ValueError(
                "No valid client predictions available."
            )

        result = total / total_weight

        # Numerical protection.
        result = np.clip(
            result,
            0.0,
            1.0,
        )

        row_sum = result.sum(
            axis=1,
            keepdims=True,
        )

        row_sum[row_sum == 0] = 1.0

        return result / row_sum

    # ------------------------------------------------------------------
    # Local explanation
    # ------------------------------------------------------------------

    def local_explanation(
        self,
        X_row: np.ndarray,
        prediction: Any = None,
        confidence: Optional[float] = None,
        reference_X: Optional[np.ndarray] = None,
    ) -> LocalExplanation:

        row = np.asarray(
            X_row,
            dtype=np.float64,
        ).reshape(1, -1)

        probabilities = self.predict_proba(
            row
        )[0]

        predicted_idx = int(
            np.argmax(probabilities)
        )

        predicted_label = self.classes[
            predicted_idx
        ]

        if hasattr(
            predicted_label,
            "item",
        ):
            predicted_label = predicted_label.item()

        pred = (
            predicted_label
            if prediction is None
            else prediction
        )

        conf = float(
            np.max(probabilities)
            if confidence is None
            else confidence
        )

        all_values = self.shap_values(
            row
        )

        values = all_values[
            0,
            :,
            predicted_idx,
        ]

        absolute_order = np.argsort(
            np.abs(values)
        )[::-1]

        top_idx = absolute_order[
            : self.top_features
        ]

        positive_idx = [
            int(i)
            for i in absolute_order
            if values[i] > 0
        ][: self.top_features]

        negative_idx = [
            int(i)
            for i in absolute_order
            if values[i] < 0
        ][: self.top_features]

        def feature_rows(
            indices: Iterable[int],
        ) -> List[Dict[str, Any]]:

            result = []

            for i in indices:

                result.append(
                    {
                        "feature": self.feature_names[i],
                        "value": float(row[0, i]),
                        "shap_value": float(values[i]),
                        "direction": (
                            "toward_prediction"
                            if values[i] > 0
                            else "away_from_prediction"
                        ),
                    }
                )

            return result

        positive = feature_rows(
            positive_idx
        )

        negative = feature_rows(
            negative_idx
        )

        top = feature_rows(
            [int(i) for i in top_idx]
        )

        human = self._human_readable(
            prediction=pred,
            confidence=conf,
            positive=positive,
            negative=negative,
            row=row[0],
            reference_X=reference_X,
        )

        return LocalExplanation(
            prediction=pred,
            confidence=conf,
            predicted_class_index=predicted_idx,
            positive_features=positive,
            negative_features=negative,
            top_features=top,
            human_readable=human,
        )

    # ------------------------------------------------------------------
    # Human-readable explanation
    # ------------------------------------------------------------------

    def _human_readable(
        self,
        prediction: Any,
        confidence: float,
        positive: List[Dict[str, Any]],
        negative: List[Dict[str, Any]],
        row: np.ndarray,
        reference_X: Optional[np.ndarray],
    ) -> str:

        lines = [
            (
                f"The federated model classified this flow as "
                f"class {prediction} with "
                f"{confidence * 100:.1f}% predicted probability."
            )
        ]

        if positive:

            lines.append(
                "Features contributing toward this prediction:"
            )

            for item in positive[: self.top_features]:

                lines.append(
                    f"- {item['feature']}: "
                    f"SHAP {item['shap_value']:+.4f}"
                )

        if negative:

            lines.append(
                "Features contributing away from this prediction:"
            )

            for item in negative[: self.top_features]:

                lines.append(
                    f"- {item['feature']}: "
                    f"SHAP {item['shap_value']:+.4f}"
                )

        if not positive and not negative:

            lines.append(
                "No non-zero feature-level SHAP contributions "
                "were returned."
            )

        lines.append(
            "SHAP contributions describe the model output and "
            "should not be interpreted as proof of causal behavior."
        )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Serialization helper
    # ------------------------------------------------------------------

    @staticmethod
    def local_explanation_to_dict(
        explanation: LocalExplanation,
    ) -> Dict[str, Any]:

        return {
            "prediction": explanation.prediction,
            "confidence": explanation.confidence,
            "predicted_class_index": (
                explanation.predicted_class_index
            ),
            "top_features": explanation.top_features,
            "positive_features": explanation.positive_features,
            "negative_features": explanation.negative_features,
            "human_readable": explanation.human_readable,
        }


# ===========================================================================
# Artifact generation
# ===========================================================================

def save_global_artifacts(
    explainer: XAIExplainer,
    X_reference: np.ndarray,
    model_version: str,
    model_hash: str,
    blockchain_verified: bool,
) -> Dict[str, str]:

    shap = _require_shap()

    os.makedirs(
        config.XAI_DIR,
        exist_ok=True,
    )

    os.makedirs(
        config.XAI_METADATA_DIR,
        exist_ok=True,
    )

    X_reference = np.asarray(
        X_reference,
        dtype=np.float64,
    )

    # ---------------------------------------------------------------
    # Bound explanation size
    # ---------------------------------------------------------------

    if (
        len(X_reference)
        > config.XAI_MAX_EXPLANATION_ROWS
    ):

        rng = np.random.default_rng(
            config.RANDOM_SEED
        )

        indices = rng.choice(
            len(X_reference),
            size=config.XAI_MAX_EXPLANATION_ROWS,
            replace=False,
        )

        X_reference = X_reference[
            indices
        ]

    if len(X_reference) == 0:

        raise ValueError(
            "XAI cannot run because X_reference is empty."
        )

    # ---------------------------------------------------------------
    # Global importance
    # ---------------------------------------------------------------

    importance = (
        explainer.global_feature_importance(
            X_reference
        )
    )

    importance_path = os.path.join(
        config.XAI_DIR,
        "global_feature_importance.csv",
    )

    importance.to_csv(
        importance_path,
        index=False,
    )

    # ---------------------------------------------------------------
    # Global importance plot
    # ---------------------------------------------------------------

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    top = importance.head(
        min(
            20,
            len(importance),
        )
    ).iloc[::-1]

    plt.figure(
        figsize=(10, 8)
    )

    plt.barh(
        top["feature"],
        top["mean_abs_shap"],
    )

    plt.xlabel(
        "Mean |SHAP value|"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Global SHAP Feature Importance"
    )

    plt.tight_layout()

    importance_plot_path = os.path.join(
        config.XAI_DIR,
        "global_feature_importance.png",
    )

    plt.savefig(
        importance_plot_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()

    # ---------------------------------------------------------------
    # Class-wise importance
    # ---------------------------------------------------------------

    classwise = (
        explainer.class_feature_importance(
            X_reference
        )
    )

    classwise_rows = []

    for class_label, frame in classwise.items():

        for _, row in frame.iterrows():

            classwise_rows.append(
                {
                    "class": class_label,
                    "feature": row["feature"],
                    "mean_abs_shap": float(
                        row["mean_abs_shap"]
                    ),
                    "rank": int(
                        row["rank"]
                    ),
                }
            )

    classwise_path = os.path.join(
        config.XAI_DIR,
        "classwise_feature_importance.csv",
    )

    pd.DataFrame(
        classwise_rows
    ).to_csv(
        classwise_path,
        index=False,
    )

    # ---------------------------------------------------------------
    # SHAP summary plot
    # ---------------------------------------------------------------

    shap_values = explainer.shap_values(
        X_reference
    )

    probabilities = explainer.predict_proba(
        X_reference
    )

    predicted_classes = np.argmax(
        probabilities,
        axis=1,
    )

    selected_values = np.take_along_axis(
        shap_values,
        predicted_classes[
            :, None, None
        ],
        axis=2,
    ).squeeze(
        axis=2
    )

    try:

        shap.summary_plot(
            selected_values,
            X_reference,
            feature_names=explainer.feature_names,
            show=False,
            max_display=min(
                20,
                len(explainer.feature_names),
            ),
        )

        summary_path = os.path.join(
            config.XAI_DIR,
            "shap_summary.png",
        )

        plt.tight_layout()

        plt.savefig(
            summary_path,
            dpi=160,
            bbox_inches="tight",
        )

        plt.close()

    except Exception as exc:

        plt.close("all")

        summary_path = ""

        warnings.warn(
            "SHAP summary plot could not be generated: "
            f"{type(exc).__name__}: {exc}"
        )

    # ---------------------------------------------------------------
    # Local explanations
    # ---------------------------------------------------------------

    predicted_indices = np.argmax(
        probabilities,
        axis=1,
    )

    confidence = np.max(
        probabilities,
        axis=1,
    )

    # Prefer predicted attack/non-benign samples when class 0
    # represents benign traffic.
    attack_mask = np.asarray(
        [
            explainer.classes[index] != 0
            for index in predicted_indices
        ]
    )

    candidate_indices = np.where(
        attack_mask
    )[0]

    if len(candidate_indices) == 0:

        candidate_indices = np.arange(
            len(X_reference)
        )

    candidate_indices = candidate_indices[
        np.argsort(
            confidence[
                candidate_indices
            ]
        )[::-1]
    ]

    candidate_indices = candidate_indices[
        : min(
            10,
            len(candidate_indices),
        )
    ]

    local_records = []

    for index in candidate_indices:

        local = explainer.local_explanation(
            X_reference[index],
            prediction=explainer.classes[
                predicted_indices[index]
            ].item()
            if hasattr(
                explainer.classes[
                    predicted_indices[index]
                ],
                "item",
            )
            else explainer.classes[
                predicted_indices[index]
            ],
            confidence=float(
                confidence[index]
            ),
            reference_X=X_reference,
        )

        record = (
            explainer.local_explanation_to_dict(
                local
            )
        )

        record["row_index"] = int(
            index
        )

        local_records.append(
            record
        )

    local_path = os.path.join(
        config.XAI_DIR,
        "local_explanations.json",
    )

    with open(
        local_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            local_records,
            file,
            indent=2,
            default=str,
        )

    # ---------------------------------------------------------------
    # Client information
    # ---------------------------------------------------------------

    client_information = []

    for client_id in sorted(
        explainer.client_models.keys()
    ):

        client_information.append(
            {
                "client_id": int(client_id),
                "weight": float(
                    explainer.client_weights.get(
                        int(client_id),
                        0.0,
                    )
                ),
                "model_type": type(
                    explainer.client_models[
                        client_id
                    ]
                ).__name__,
                "shap_backend": (
                    explainer.explainer_backend.get(
                        int(client_id),
                        "not_initialized",
                    )
                ),
            }
        )

    # ---------------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------------

    metadata = {
        "method": "SHAP",
        "explainer": "TreeExplainer",
        "model_type": (
            "XGBoost weighted federated ensemble"
        ),
        "top_features": int(
            config.XAI_TOP_FEATURES
        ),
        "background_samples": int(
            config.XAI_BACKGROUND_SAMPLES
        ),
        "samples_explained": int(
            len(X_reference)
        ),
        "model_version": model_version,
        "model_hash": model_hash,
        "blockchain_verified": bool(
            blockchain_verified
        ),
        "feature_count": len(
            explainer.feature_names
        ),
        "classes": [
            c.item()
            if hasattr(c, "item")
            else c
            for c in explainer.classes
        ],
        "client_models": client_information,
        "shap_version": getattr(
            shap,
            "__version__",
            "unknown",
        ),
    }

    metadata_path = os.path.join(
        config.XAI_METADATA_DIR,
        "xai_metadata.json",
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
            default=str,
        )

    # ---------------------------------------------------------------
    # Return artifact paths
    # ---------------------------------------------------------------

    artifacts = {
        "importance": importance_path,
        "importance_plot": importance_plot_path,
        "classwise_importance": classwise_path,
        "summary": summary_path,
        "local_explanations": local_path,
        "metadata": metadata_path,
    }

    return artifacts