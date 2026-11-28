"""
blockchain/blockchain.py
========================
A lightweight permissioned/private blockchain for research auditing.

This is intentionally not a cryptocurrency or public consensus network.
The FL coordinator appends signed-by-hash audit events for participating
organizations. Persistence is JSON so the chain survives application restarts.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, List, Optional

import config
from blockchain.block import Block
from utils.logger import get_logger

logger = get_logger("blockchain")


class Blockchain:
    GENESIS_PREVIOUS_HASH = "0" * 64

    def __init__(self, path: str = config.BLOCKCHAIN_FILE, reset: bool = False) -> None:
        self.path = path
        self.blocks: List[Block] = []
        if not reset:
            self._load()
        if not self.blocks:
            self._create_genesis()
            self._persist()
        elif not self.validate_chain():
            raise ValueError(f"Blockchain at {self.path} is invalid; refusing to append.")

    def _create_genesis(self) -> None:
        genesis = Block.create(
            index=0,
            previous_hash=self.GENESIS_PREVIOUS_HASH,
            data={"event": "GENESIS", "network": "FL-HE-NIDS-private-ledger"},
        )
        self.blocks = [genesis]

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.blocks = [Block.from_dict(x) for x in payload.get("blocks", [])]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Unable to load blockchain: {exc}") from exc

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        payload = {"version": 1, "blocks": [b.to_dict() for b in self.blocks]}
        fd, tmp = tempfile.mkstemp(prefix=".blockchain-", suffix=".json", dir=os.path.dirname(self.path) or ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @property
    def latest_block(self) -> Block:
        return self.blocks[-1]

    def add_block(self, data: Dict[str, Any]) -> Block:
        if not self.validate_chain():
            raise ValueError("Cannot append to an invalid blockchain.")
        block = Block.create(
            index=len(self.blocks),
            previous_hash=self.latest_block.hash,
            data=data,
        )
        self.blocks.append(block)
        self._persist()
        logger.info(
            "Block #%d appended | event=%s | hash=%s",
            block.index, data.get("event", "UNKNOWN"), block.hash[:16],
        )
        return block

    def validate_chain(self) -> bool:
        if not self.blocks:
            return False
        genesis = self.blocks[0]
        if genesis.index != 0 or genesis.previous_hash != self.GENESIS_PREVIOUS_HASH:
            return False
        if not genesis.is_valid() or genesis.data.get("event") != "GENESIS":
            return False
        for previous, current in zip(self.blocks, self.blocks[1:]):
            if current.index != previous.index + 1:
                return False
            if current.previous_hash != previous.hash:
                return False
            if not current.is_valid():
                return False
        return True

    def find_events(self, event: Optional[str] = None) -> List[Block]:
        if event is None:
            return list(self.blocks)
        return [b for b in self.blocks if b.data.get("event") == event]

    def find_model(self, model_version: str) -> Optional[Dict[str, Any]]:
        matches = [
            b.data for b in self.blocks
            if b.data.get("event") == "MODEL_REGISTERED"
            and b.data.get("model_version") == model_version
        ]
        return matches[-1] if matches else None
