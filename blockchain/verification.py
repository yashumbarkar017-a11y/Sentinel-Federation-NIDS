"""
blockchain/verification.py
===========================
High-level verification helpers used by training, evaluation and the dashboard.
"""
from __future__ import annotations
from typing import Dict

from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry


def validate_blockchain(blockchain: Blockchain) -> Dict:
    valid = blockchain.validate_chain()
    return {
        "valid": valid,
        "status": "VALID" if valid else "INVALID",
        "total_blocks": len(blockchain.blocks),
        "latest_block": blockchain.latest_block.index if blockchain.blocks else None,
        "latest_hash": blockchain.latest_block.hash if blockchain.blocks else None,
    }


def verify_model(blockchain: Blockchain, model_path: str, model_version: str | None = None) -> Dict:
    return ModelRegistry(blockchain).verify_model(model_path, model_version)
