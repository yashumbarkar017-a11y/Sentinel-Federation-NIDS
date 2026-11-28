"""
blockchain/block.py
===================
Immutable-style block record used by the local permissioned audit ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict
import hashlib
import json


@dataclass
class Block:
    index: int
    timestamp: str
    previous_hash: str
    data: Dict[str, Any]
    hash: str

    @staticmethod
    def compute_hash(index: int, timestamp: str, previous_hash: str, data: Dict[str, Any]) -> str:
        payload = {
            "index": index,
            "timestamp": timestamp,
            "previous_hash": previous_hash,
            "data": data,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def create(cls, index: int, previous_hash: str, data: Dict[str, Any]) -> "Block":
        timestamp = datetime.now(timezone.utc).isoformat()
        digest = cls.compute_hash(index, timestamp, previous_hash, data)
        return cls(index, timestamp, previous_hash, data, digest)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Block":
        return cls(
            index=int(payload["index"]),
            timestamp=str(payload["timestamp"]),
            previous_hash=str(payload["previous_hash"]),
            data=dict(payload["data"]),
            hash=str(payload["hash"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "previous_hash": self.previous_hash,
            "data": self.data,
            "hash": self.hash,
        }

    def is_valid(self) -> bool:
        return self.hash == self.compute_hash(
            self.index, self.timestamp, self.previous_hash, self.data
        )
