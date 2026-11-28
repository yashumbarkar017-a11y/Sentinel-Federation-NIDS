
"""
federated/trainer.py
====================
Top-level federated training orchestrator.

Responsibilities:
1. Load and partition CIC-IDS2018 datasets.
2. Initialize participating federated clients.
3. Initialize the global federated server.
4. Execute communication rounds.
5. Perform secure aggregation and HE validation through server.
6. Broadcast the updated global model.
7. Return complete round-by-round training history.

Compatible with:
- federated.client.FederatedClient
- federated.dataset_partition.DatasetPartitioner
- federated.server.FederatedServer
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np

import config

from federated.client import FederatedClient
from federated.dataset_partition import DatasetPartitioner
from federated.server import FederatedServer, RoundResult

from utils.logger import get_training_logger


logger = get_training_logger("federated.trainer")


class FederatedTrainer:

    def __init__(
        self,
        seed: int = config.RANDOM_SEED,
    ) -> None:

        self.seed = seed

        # Reproducibility
        np.random.seed(seed)
        random.seed(seed)

        self.partitioner = DatasetPartitioner()

        self.clients: Dict[int, FederatedClient] = {}

        self.server: FederatedServer | None = None

        self.global_classes: List[int] = []

        self.training_history: List[RoundResult] = []

        self.is_setup = False

        logger.info(
            "FederatedTrainer initialized | seed=%d",
            self.seed,
        )

    # ========================================================
    # STEP 1: DATASET LOADING AND CLIENT INITIALIZATION
    # ========================================================

    def setup(self) -> None:

        if self.is_setup:
            logger.info(
                "Federated system already initialized."
            )
            return

        logger.info("=" * 70)
        logger.info("FEDERATED SYSTEM INITIALIZATION")
        logger.info("=" * 70)

        logger.info(
            "Loading dataset | partition strategy=%s",
            config.PARTITION_STRATEGY,
        )

        # Load client-specific training datasets.
        client_datasets, global_classes = (
            self.partitioner.load()
        )

        # Load independent global test dataset.
        X_test, y_test, test_features = (
            self.partitioner.load_global_test()
        )

        if not client_datasets:
            raise RuntimeError(
                "No client datasets were loaded. "
                "Check dataset files and config.py."
            )

        if len(y_test) == 0:
            raise RuntimeError(
                "Global test dataset is empty."
            )

        self.global_classes = global_classes

        # Initialize federated clients.
        self.clients = {
            cid: FederatedClient(
                client_id=cid,
                dataset=dataset,
                global_classes=global_classes,
            )
            for cid, dataset in client_datasets.items()
        }

        if len(self.clients) == 0:
            raise RuntimeError(
                "No federated clients were initialized."
            )

        # Initialize central federated server.
        self.server = FederatedServer(
            clients=self.clients,
            global_classes=global_classes,
            X_test=X_test,
            y_test=y_test,
            seed=self.seed,
        )

        self.is_setup = True

        logger.info("-" * 70)

        logger.info(
            "Federated setup completed successfully."
        )

        logger.info(
            "Number of clients: %d",
            len(self.clients),
        )

        logger.info(
            "Number of global classes: %d",
            len(self.global_classes),
        )

        logger.info(
            "Global test samples: %d",
            len(y_test),
        )

        logger.info(
            "Global test features: %d",
            len(test_features),
        )

        logger.info("-" * 70)

    # ========================================================
    # STEP 2: FEDERATED TRAINING
    # ========================================================

    def run(
        self,
        rounds: int = config.COMMUNICATION_ROUNDS,
        local_epochs: int = config.LOCAL_EPOCHS,
    ) -> List[RoundResult]:

        # Validate input parameters.
        if rounds < 1:
            raise ValueError(
                "Communication rounds must be at least 1."
            )

        if local_epochs < 1:
            raise ValueError(
                "Local epochs must be at least 1."
            )

        # Initialize clients and server if necessary.
        if not self.is_setup:
            self.setup()

        if self.server is None:
            raise RuntimeError(
                "Federated server initialization failed."
            )

        logger.info("=" * 70)

        logger.info(
            "STARTING FEDERATED LEARNING"
        )

        logger.info(
            "Communication rounds: %d",
            rounds,
        )

        logger.info(
            "Local epochs: %d",
            local_epochs,
        )

        logger.info(
            "Participating clients: %d",
            len(self.clients),
        )

        logger.info("=" * 70)

        history: List[RoundResult] = []

        # ====================================================
        # COMMUNICATION ROUND LOOP
        # ====================================================

        for round_num in range(1, rounds + 1):

            logger.info("")
            logger.info("=" * 70)

            logger.info(
                "COMMUNICATION ROUND %d / %d",
                round_num,
                rounds,
            )

            logger.info("=" * 70)

            # ------------------------------------------------
            # STEP A: LOCAL TRAINING AND SECURE AGGREGATION
            # ------------------------------------------------

            result = self.server.run_round(
                round_num=round_num,
                local_epochs=local_epochs,
            )

            if result is None:
                raise RuntimeError(
                    f"Server returned no result for round {round_num}."
                )

            # ------------------------------------------------
            # STEP B: GLOBAL MODEL BROADCAST
            # ------------------------------------------------

            broadcast = self.server.broadcast(result)

            # ------------------------------------------------
            # STEP C: RECORD ROUND HISTORY
            # ------------------------------------------------

            history.append(result)

            self.training_history = history.copy()

            # ------------------------------------------------
            # STEP D: LOG GLOBAL PERFORMANCE
            # ------------------------------------------------

            metrics = result.global_metrics

            logger.info("-" * 70)

            logger.info(
                "ROUND %d RESULTS",
                round_num,
            )

            logger.info(
                "Accuracy: %.4f",
                metrics.accuracy,
            )

            logger.info(
                "Macro F1: %.4f",
                metrics.f1_macro,
            )

            logger.info(
                "Loss: %.6f",
                metrics.loss,
            )

            logger.info(
                "Model version: %s",
                broadcast.model_version,
            )

            logger.info(
                "HE validation: %s",
                broadcast.validation_passed,
            )

            logger.info(
                "Global model hash: %s",
                result.global_model_hash,
            )

            logger.info(
                "Participating clients: %s",
                result.participating_clients,
            )

            logger.info("-" * 70)

        # ====================================================
        # TRAINING COMPLETION
        # ====================================================

        logger.info("")
        logger.info("=" * 70)

        logger.info(
            "FEDERATED TRAINING COMPLETED"
        )

        logger.info(
            "Total completed rounds: %d",
            len(history),
        )

        logger.info(
            "Total participating clients: %d",
            len(self.clients),
        )

        logger.info(
            "Final accuracy: %.4f",
            history[-1].global_metrics.accuracy,
        )

        logger.info(
            "Final macro F1: %.4f",
            history[-1].global_metrics.f1_macro,
        )

        logger.info("=" * 70)

        return history

    # ========================================================
    # STEP 3: ACCESS TRAINING HISTORY
    # ========================================================

    def get_history(self) -> List[RoundResult]:

        return self.training_history.copy()

    # ========================================================
    # STEP 4: ACCESS GLOBAL MODEL
    # ========================================================

    def get_global_model(self):

        if self.server is None:
            raise RuntimeError(
                "Federated server has not been initialized."
            )

        return self.server.global_model
