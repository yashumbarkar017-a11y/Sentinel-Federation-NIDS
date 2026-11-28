"""
blockchain/model_registry.py
============================
Registers and verifies model artifacts using SHA-256. The binary model stays
off-chain; only its fingerprint and minimal metadata are recorded.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import config
from blockchain.blockchain import Blockchain
from blockchain.hashing import sha256_file
from utils.logger import get_logger

logger = get_logger("blockchain.model_registry")


class ModelRegistry:
    def __init__(self, blockchain: Blockchain) -> None:
        self.blockchain = blockchain

    def register_model(
        self,
        model_path: str,
        model_version: str,
        training_round: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        model_hash = sha256_file(model_path)
        data = {
            "event": "MODEL_REGISTERED",
            "model_id": model_hash[:16],
            "model_version": model_version,
            "training_round": int(training_round),
            "model_hash": model_hash,
            "artifact_name": os.path.basename(model_path),
            "verification_status": "REGISTERED",
        }
        if extra:
            data.update(extra)
        block = self.blockchain.add_block(data)
        record = dict(data)
        record["block_index"] = block.index
        record["block_hash"] = block.hash
        logger.info("Registered model %s | version=%s | block=%d", model_hash[:16], model_version, block.index)
        return record

    def verify_model(self, model_path: str, model_version: Optional[str] = None) -> Dict[str, Any]:
        if not os.path.isfile(model_path):
            return {"verified": False, "status": "MISSING_MODEL", "current_hash": None, "registered_hash": None}
        current_hash = sha256_file(model_path)
        candidates = [
            b.data for b in self.blockchain.find_events("MODEL_REGISTERED")
            if model_version is None or b.data.get("model_version") == model_version
        ]
        if not candidates:
            return {"verified": False, "status": "UNREGISTERED", "current_hash": current_hash, "registered_hash": None}
        registered = candidates[-1]
        ok = current_hash == registered.get("model_hash")
        return {
            "verified": ok,
            "status": "VERIFIED" if ok else "TAMPERED",
            "current_hash": current_hash,
            "registered_hash": registered.get("model_hash"),
            "model_version": registered.get("model_version"),
            "block_index": next(
                (b.index for b in self.blockchain.find_events("MODEL_REGISTERED")
                 if b.data is registered), None
            ),
        }
