"""
explain.py
==========

Run SHAP/XAI on the blockchain-verified federated XGBoost ensemble.

Usage:

    python explain.py

    python explain.py --model-path outputs/models/global_model.pkl

    python explain.py --samples 100

    python explain.py --allow-unverified

    python explain.py --local-index 0
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import traceback

import numpy as np
import pandas as pd

import config

from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry
from federated.dataset_partition import DatasetPartitioner
from xai.explainer import (
    XAIExplainer,
    save_global_artifacts,
)


# ============================================================================
# Arguments
# ============================================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Generate SHAP explanations for the "
            "blockchain-verified federated XGBoost ensemble."
        )
    )

    parser.add_argument(
        "--model-path",
        default=os.path.join(
            config.MODELS_DIR,
            "global_model.pkl",
        ),
        help="Path to the persisted federated model bundle.",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help=(
            "Maximum number of test samples to explain. "
            "Default uses XAI_MAX_EXPLANATION_ROWS."
        ),
    )

    parser.add_argument(
        "--local-index",
        type=int,
        default=0,
        help=(
            "Index of the bounded XAI sample to use for "
            "the optional local explanation."
        ),
    )

    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help=(
            "Run XAI even if the model is not registered/verified. "
            "Use only for controlled research or debugging."
        ),
    )

    parser.add_argument(
        "--skip-blockchain",
        action="store_true",
        help=(
            "Skip blockchain validation. "
            "Use only for debugging."
        ),
    )

    return parser.parse_args()


# ============================================================================
# Model loading
# ============================================================================

def load_model_bundle(
    model_path: str,
):

    if not os.path.isfile(model_path):

        raise FileNotFoundError(
            "\nGlobal model not found:\n"
            f"    {model_path}\n\n"
            "Run training first, for example:\n"
            "    python train.py\n"
        )

    try:

        with open(
            model_path,
            "rb",
        ) as file:

            bundle = pickle.load(file)

    except Exception as exc:

        raise RuntimeError(
            "\nCould not load model bundle.\n"
            f"Path : {model_path}\n"
            f"Error: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(
        bundle,
        dict,
    ):

        raise TypeError(
            "The persisted model is not a dictionary bundle. "
            f"Received: {type(bundle).__name__}"
        )

    return bundle


# ============================================================================
# Bundle information
# ============================================================================

def print_bundle_information(
    bundle,
) -> None:

    print("\nMODEL BUNDLE")
    print("-" * 60)

    print(
        "Keys:",
        ", ".join(
            str(key)
            for key in bundle.keys()
        ),
    )

    if "model_version" in bundle:

        print(
            "Model Version:",
            bundle["model_version"],
        )

    if "classes" in bundle:

        classes = bundle["classes"]

        try:
            classes = list(classes)
        except TypeError:
            pass

        print(
            "Classes:",
            classes,
        )

    client_models = (
        bundle.get("client_models")
        or bundle.get("models")
        or bundle.get("boosters")
    )

    if client_models is not None:

        if isinstance(
            client_models,
            dict,
        ):

            print(
                "Client Models:",
                sorted(
                    client_models.keys()
                ),
            )

        else:

            print(
                "Client Models:",
                len(client_models),
            )

    weights = (
        bundle.get("client_weights")
        or bundle.get("weights")
    )

    if weights is not None:

        print(
            "Client Weights:",
            weights,
        )


# ============================================================================
# Main
# ============================================================================

def main() -> None:

    args = parse_args()

    print("=" * 70)
    print("FEDERATED XGBOOST — EXPLAINABLE AI")
    print("=" * 70)

    # ----------------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------------

    print(
        "\n[1/6] Loading model..."
    )

    bundle = load_model_bundle(
        args.model_path
    )

    print(
        f"Model path: {args.model_path}"
    )

    print_bundle_information(
        bundle
    )

    # ----------------------------------------------------------------------
    # Blockchain
    # ----------------------------------------------------------------------

    print(
        "\n[2/6] Checking blockchain..."
    )

    chain_valid = True

    if not args.skip_blockchain:

        blockchain = Blockchain()

        chain_valid = (
            blockchain.validate_chain()
        )

        if not chain_valid:

            raise RuntimeError(
                "\nXAI STOPPED\n"
                "Blockchain integrity verification failed.\n\n"
                "If this is intentional research/debugging, "
                "use --skip-blockchain."
            )

        print(
            "Blockchain: VALID"
        )

    else:

        print(
            "Blockchain: SKIPPED"
        )

    # ----------------------------------------------------------------------
    # Model registry
    # ----------------------------------------------------------------------

    print(
        "\n[3/6] Verifying model..."
    )

    verification = {
        "verified": False,
        "status": "SKIPPED",
        "current_hash": "",
    }

    if not args.skip_blockchain:

        registry = ModelRegistry(
            Blockchain()
        )

        verification = (
            registry.verify_model(
                args.model_path
            )
        )

        print(
            "Model verification:",
            verification.get(
                "status",
                "UNKNOWN",
            ),
        )

        if (
            not verification.get(
                "verified",
                False,
            )
            and not args.allow_unverified
        ):

            raise RuntimeError(
                "\nXAI STOPPED\n"
                f"Model verification failed: "
                f"{verification.get('status')}\n\n"
                "For debugging only, use:\n"
                "    python explain.py --allow-unverified"
            )

    else:

        print(
            "Model verification: SKIPPED"
        )

    # ----------------------------------------------------------------------
    # Dataset
    # ----------------------------------------------------------------------

    print(
        "\n[4/6] Loading test data..."
    )

    X_test, _, feature_names = (
        DatasetPartitioner()
        .load_global_test()
    )

    X_test = np.asarray(
        X_test,
        dtype=np.float64,
    )

    print(
        "Test shape:",
        X_test.shape,
    )

    print(
        "Feature count:",
        len(feature_names),
    )

    if X_test.shape[1] != len(
        feature_names
    ):

        raise ValueError(
            "\nDataset/feature mismatch:\n"
            f"X_test columns : {X_test.shape[1]}\n"
            f"Feature names  : {len(feature_names)}"
        )

    # ----------------------------------------------------------------------
    # Limit samples
    # ----------------------------------------------------------------------

    maximum = int(
        config.XAI_MAX_EXPLANATION_ROWS
    )

    if args.samples is not None:

        if args.samples <= 0:

            raise ValueError(
                "--samples must be greater than zero."
            )

        maximum = min(
            maximum,
            args.samples,
        )

    if len(X_test) > maximum:

        rng = np.random.default_rng(
            config.RANDOM_SEED
        )

        indices = rng.choice(
            len(X_test),
            size=maximum,
            replace=False,
        )

        X_explain = X_test[
            indices
        ]

    else:

        X_explain = X_test

    print(
        "Samples for XAI:",
        len(X_explain),
    )

    # ----------------------------------------------------------------------
    # Build XAI
    # ----------------------------------------------------------------------

    print(
        "\n[5/6] Initializing SHAP..."
    )

    explainer = (
        XAIExplainer.from_background_frame(
            model_bundle=bundle,
            feature_names=feature_names,
            X_reference=X_explain,
            top_features=config.XAI_TOP_FEATURES,
        )
    )

    print(
        "XAI initialized successfully."
    )

    # ----------------------------------------------------------------------
    # Calculate artifacts
    # ----------------------------------------------------------------------

    print(
        "\n[6/6] Generating XAI artifacts..."
    )

    artifacts = save_global_artifacts(
        explainer=explainer,
        X_reference=X_explain,
        model_version=str(
            bundle.get(
                "model_version",
                "unknown",
            )
        ),
        model_hash=str(
            verification.get(
                "current_hash",
                "",
            )
        ),
        blockchain_verified=bool(
            verification.get(
                "verified",
                False,
            )
            and chain_valid
        ),
    )

    # ----------------------------------------------------------------------
    # Print global ranking
    # ----------------------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TOP GLOBAL XAI FEATURES")
    print("=" * 70)

    importance_path = artifacts.get(
        "importance"
    )

    if importance_path and os.path.isfile(
        importance_path
    ):

        importance = pd.read_csv(
            importance_path
        )

        for _, row in importance.head(
            15
        ).iterrows():

            print(
                f"{int(row['rank']):2d}. "
                f"{row['feature']} "
                f"(mean |SHAP| = "
                f"{float(row['mean_abs_shap']):.6f})"
            )

    # ----------------------------------------------------------------------
    # Local explanation
    # ----------------------------------------------------------------------

    if len(X_explain) > 0:

        local_index = args.local_index

        if (
            local_index < 0
            or local_index >= len(X_explain)
        ):

            local_index = 0

        local = (
            explainer.local_explanation(
                X_explain[
                    local_index
                ],
                reference_X=X_explain,
            )
        )

        print("\n")
        print("=" * 70)
        print("LOCAL EXPLANATION")
        print("=" * 70)

        print(
            f"Sample index : {local_index}"
        )

        print(
            f"Prediction   : {local.prediction}"
        )

        print(
            f"Confidence   : "
            f"{local.confidence * 100:.2f}%"
        )

        print("\nTop contributing features:")

        for item in local.top_features:

            print(
                f"  {item['feature']:<30} "
                f"{item['shap_value']:+.6f}"
            )

    # ----------------------------------------------------------------------
    # Artifact list
    # ----------------------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("XAI ARTIFACTS")
    print("=" * 70)

    for name, path in artifacts.items():

        status = (
            "OK"
            if path
            and os.path.exists(path)
            else "NOT CREATED"
        )

        print(
            f"{status:<12} "
            f"{name:<25} "
            f"{path}"
        )

    # ----------------------------------------------------------------------
    # Final status
    # ----------------------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("XAI COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        "\nThe generated artifacts can now be consumed "
        "by dashboard.py."
    )


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nXAI cancelled by user."
        )

        sys.exit(130)

    except Exception as exc:

        print("\n")
        print("=" * 70)
        print("XAI FAILED")
        print("=" * 70)

        print(
            f"\nError type: {type(exc).__name__}"
        )

        print(
            f"Error: {exc}"
        )

        print("\nFull traceback:")

        traceback.print_exc()

        print("\n")
        print(
            "Useful diagnostic command:"
        )

        print(
            "    python -c "
            "\"import shap,xgboost,numpy; "
            "print('SHAP',shap.__version__); "
            "print('XGBoost',xgboost.__version__); "
            "print('NumPy',numpy.__version__)\""
        )

        sys.exit(1)