"""
train.py
========
Entry point: Dataset -> Federated Learning -> Homomorphic Encryption
-> Secure Aggregation -> Global XGBoost Model -> XAI and reports.

Usage:
    python train.py
    python train.py --rounds 20 --local-epochs 20
    python train.py --rounds 20 --local-epochs 20 --participation-ratio 1.0
    python train.py --partition noniid
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import config
from federated.trainer import FederatedTrainer
from utils.logger import get_logger
from blockchain.model_registry import ModelRegistry
from utils.visualization import (
    plot_client_comparison,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_round_metric,
)
from xai.explainer import XAIExplainer, save_global_artifacts

logger = get_logger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run federated NIDS training with HE-secured aggregation."
    )
    parser.add_argument("--rounds", type=int, default=config.COMMUNICATION_ROUNDS)
    parser.add_argument("--local-epochs", type=int, default=config.LOCAL_EPOCHS)
    parser.add_argument(
        "--participation-ratio",
        type=float,
        default=config.PARTICIPATION_RATIO,
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=config.PARTITION_STRATEGY,
        choices=["preassigned", "iid", "noniid"],
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return parser.parse_args()


def _round_history_to_json(history) -> list[dict]:
    """Convert RoundResult objects into JSON-serializable dictionaries."""
    payload = []

    for result in history:
        payload.append({
            "round_num": int(result.round_num),
            "participating_clients": [
                int(cid) for cid in result.participating_clients
            ],
            "model_version": str(result.model_version),
            "validation_passed": bool(result.validation_passed),
            "validation_max_error": float(result.validation_max_error),
            "global_metrics": result.global_metrics.to_dict(),
            "local_metrics": {
                str(cid): update.metrics.to_dict()
                for cid, update in result.local_updates.items()
            },
            "blockchain_records": [
                asdict(record) for record in result.blockchain_records
            ],
            "global_model_hash": result.global_model_hash,
            "blockchain_block_indices": result.blockchain_block_indices,
            "blockchain_status": result.blockchain_status,
        })

    return payload


def _atomic_json_write(path: str, data) -> None:
    """Write JSON through a temporary file to avoid partial dashboard reads."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            delete=False,
            suffix=".tmp",
        ) as temp_file:
            json.dump(data, temp_file, indent=2, default=str)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temporary_path = temp_file.name

        os.replace(temporary_path, destination)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _atomic_pickle_write(path: str, data) -> None:
    """Persist the final model bundle atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            delete=False,
            suffix=".tmp",
        ) as temp_file:
            pickle.dump(data, temp_file)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temporary_path = temp_file.name

        os.replace(temporary_path, destination)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def main() -> None:
    args = parse_args()

    if args.rounds < 1:
        raise ValueError("--rounds must be at least 1.")
    if args.local_epochs < 1:
        raise ValueError("--local-epochs must be at least 1.")
    if not 0 < args.participation_ratio <= 1:
        raise ValueError("--participation-ratio must be in (0, 1].")

    # Apply CLI values to the project's configuration.
    config.COMMUNICATION_ROUNDS = args.rounds
    config.LOCAL_EPOCHS = args.local_epochs
    config.PARTICIPATION_RATIO = args.participation_ratio
    config.PARTITION_STRATEGY = args.partition
    config.RANDOM_SEED = args.seed

    logger.info(
        "Starting federated training | rounds=%d local_epochs=%d "
        "participation=%.2f partition=%s",
        args.rounds,
        args.local_epochs,
        args.participation_ratio,
        args.partition,
    )

    start_time = time.time()

    trainer = FederatedTrainer(seed=args.seed)
    trainer.setup()
    history = trainer.run(
        rounds=args.rounds,
        local_epochs=args.local_epochs,
    )

    elapsed = time.time() - start_time

    if not history:
        raise RuntimeError(
            "Federated training returned no rounds. "
            "No model or history was saved."
        )

    if len(history) != args.rounds:
        logger.warning(
            "Requested %d rounds but trainer returned %d.",
            args.rounds,
            len(history),
        )

    logger.info("Federated training completed in %.1f seconds.", elapsed)

    # ------------------------------------------------------------
    # Persist all round metrics and blockchain metadata
    # ------------------------------------------------------------
    history_json = _round_history_to_json(history)
    history_path = os.path.join(
        config.METADATA_DIR,
        "round_history.json",
    )
    _atomic_json_write(history_path, history_json)

    logger.info(
        "Saved %d training rounds -> %s",
        len(history_json),
        history_path,
    )

    # ------------------------------------------------------------
    # Persist final global ensemble
    # ------------------------------------------------------------
    model_bundle = {
        "classes": trainer.global_classes,
        "client_weights": trainer.server.global_model.client_weights,
        "client_models": {
            cid: client.model.booster_estimator
            for cid, client in trainer.clients.items()
        },
        "model_version": trainer.server.global_model.model_version_tag,
    }

    model_path = os.path.join(
        config.MODELS_DIR,
        "global_model.pkl",
    )
    _atomic_pickle_write(model_path, model_bundle)

    logger.info("Saved global ensemble model -> %s", model_path)

    # ------------------------------------------------------------
    # Register actual persisted model fingerprint on blockchain
    # ------------------------------------------------------------
    last_round = history[-1]
    registry = ModelRegistry(trainer.server.blockchain)

    registration = registry.register_model(
        model_path=model_path,
        model_version=trainer.server.global_model.model_version_tag,
        training_round=last_round.round_num,
        extra={
            "round_model_hash": last_round.global_model_hash,
            "xai_method": "SHAP TreeExplainer",
            "xai_enabled": bool(config.XAI_ENABLED),
            "xai_top_features": int(config.XAI_TOP_FEATURES),
            "communication_rounds": len(history),
        },
    )

    logger.info(
        "Final model registered | block=%s | artifact_hash=%s",
        registration.get("block_index"),
        str(registration.get("model_hash", ""))[:16],
    )

    # ------------------------------------------------------------
    # Explain only the blockchain-verified persisted model
    # ------------------------------------------------------------
    if config.XAI_ENABLED:
        verification = registry.verify_model(
            model_path,
            trainer.server.global_model.model_version_tag,
        )

        if not verification.get("verified"):
            raise RuntimeError(
                "XAI refused to explain the final model because "
                f"verification failed: {verification.get('status')}"
            )

        with open(model_path, "rb") as model_file:
            verified_bundle = pickle.load(model_file)

        X_test_for_xai, _, feature_names_for_xai = (
            trainer.partitioner.load_global_test()
        )

        xai_explainer = XAIExplainer.from_background_frame(
            verified_bundle,
            feature_names_for_xai,
            X_test_for_xai,
            top_features=config.XAI_TOP_FEATURES,
        )

        xai_artifacts = save_global_artifacts(
            explainer=xai_explainer,
            X_reference=X_test_for_xai,
            model_version=verified_bundle["model_version"],
            model_hash=verification["current_hash"],
            blockchain_verified=True,
        )

        logger.info("XAI artifacts generated: %s", xai_artifacts)

    # ------------------------------------------------------------
    # Generate round-wise plots
    # ------------------------------------------------------------
    round_numbers = [result.round_num for result in history]
    client_ids = sorted(trainer.clients.keys())

    global_accuracy = [
        result.global_metrics.accuracy for result in history
    ]
    global_f1 = [
        result.global_metrics.f1_macro for result in history
    ]
    global_loss = [
        result.global_metrics.loss for result in history
    ]

    client_accuracy = {cid: [] for cid in client_ids}
    client_f1 = {cid: [] for cid in client_ids}

    for result in history:
        for cid in client_ids:
            update = result.local_updates.get(cid)
            client_accuracy[cid].append(
                update.metrics.accuracy if update else np.nan
            )
            client_f1[cid].append(
                update.metrics.f1_macro if update else np.nan
            )

    plot_round_metric(
        round_numbers,
        global_accuracy,
        "Accuracy",
        "round_vs_accuracy.png",
        client_accuracy,
    )
    plot_round_metric(
        round_numbers,
        global_f1,
        "F1 Score (macro)",
        "round_vs_f1.png",
        client_f1,
    )
    plot_round_metric(
        round_numbers,
        global_loss,
        "Loss (log-loss)",
        "round_vs_loss.png",
    )

    final_round = history[-1]

    plot_client_comparison(
        client_ids=final_round.participating_clients,
        metric_values=[
            final_round.local_updates[cid].metrics.f1_macro
            for cid in final_round.participating_clients
        ],
        metric_name="F1 Score (macro)",
        round_num=final_round.round_num,
        filename="client_comparison_final_round.png",
    )

    plot_confusion_matrix(
        np.array(final_round.global_metrics.confusion_matrix),
        classes=trainer.global_classes,
        filename="global_confusion_matrix_final_round.png",
        title=f"Global Model Confusion Matrix (Round {final_round.round_num})",
    )

    X_test, y_test, _ = trainer.partitioner.load_global_test()
    plot_roc_curve(
        y_test,
        final_round.global_proba,
        classes=trainer.global_classes,
        filename="global_roc_curve_final_round.png",
    )

    logger.info("All plots saved to %s", config.PLOTS_DIR)
    logger.info(
        "FINAL GLOBAL MODEL (round %d) -> %s",
        final_round.round_num,
        final_round.global_metrics.summary(),
    )
    logger.info(
        "Training finished: %d rounds in %.1f seconds.",
        len(history),
        elapsed,
    )


if __name__ == "__main__":
    main()
