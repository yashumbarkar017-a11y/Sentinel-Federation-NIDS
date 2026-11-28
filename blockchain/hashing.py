"""
blockchain/hashing.py
=====================
Cryptographic hashing helpers. Only hashes and metadata are intended for the
blockchain; raw data, HE keys and model binaries remain off-chain.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_json(data: Any) -> str:
    return sha256_bytes(canonical_json(data))


def hash_global_model(global_model) -> str:
    """Deterministically fingerprint the in-memory weighted XGBoost ensemble."""
    h = hashlib.sha256()
    header = {
        "classes": list(global_model.classes),
        "weights": {str(k): float(v) for k, v in sorted(global_model.client_weights.items())},
        "version": int(global_model.version),
    }
    h.update(canonical_json(header))
    for client_id in sorted(global_model._clients):
        h.update(str(client_id).encode("utf-8"))
        estimator = global_model._clients[client_id].model.booster_estimator
        h.update(estimator.get_booster().save_raw())
    return h.hexdigest()
