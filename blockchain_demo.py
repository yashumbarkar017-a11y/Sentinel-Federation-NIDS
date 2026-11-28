"""
blockchain_demo.py
==================
Controlled integrity demonstrations. Never changes the real registered model
or blockchain; it works on temporary copies.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import config
from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry


def demo_model_tamper(model_path: str) -> None:
    blockchain = Blockchain()
    registry = ModelRegistry(blockchain)
    original = registry.verify_model(model_path)
    if not original["verified"]:
        raise RuntimeError(f"Model is not currently verified: {original['status']}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
        tmp.write(open(model_path, "rb").read())
        tmp_path = tmp.name
    try:
        with open(tmp_path, "r+b") as f:
            f.seek(0)
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 0x01]))
        result = registry.verify_model(tmp_path, original["model_version"])
        print(json.dumps({
            "test": "MODEL_TAMPER",
            "expected": "TAMPERED",
            "actual": result["status"],
            "passed": result["status"] == "TAMPERED",
        }, indent=2))
    finally:
        os.unlink(tmp_path)


def demo_chain_tamper() -> None:
    blockchain = Blockchain()
    if len(blockchain.blocks) < 2:
        raise RuntimeError("Run training first so the chain contains audit blocks.")
    with tempfile.TemporaryDirectory() as td:
        temp_chain = os.path.join(td, "blockchain.json")
        shutil.copy2(config.BLOCKCHAIN_FILE, temp_chain)
        payload = json.load(open(temp_chain, "r", encoding="utf-8"))
        payload["blocks"][1]["data"]["verification_status"] = "TAMPERED"
        json.dump(payload, open(temp_chain, "w", encoding="utf-8"), indent=2)
        tampered = Blockchain(path=temp_chain)
        # Constructor intentionally refuses an invalid persisted chain, so use
        # the blocks directly for a demonstration without modifying the real ledger.
        print("Unexpectedly accepted invalid chain:", tampered.validate_chain())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tamper", action="store_true")
    parser.add_argument("--chain-tamper", action="store_true")
    args = parser.parse_args()
    model_path = os.path.join(config.MODELS_DIR, "global_model.pkl")
    if args.model_tamper:
        demo_model_tamper(model_path)
    if args.chain_tamper:
        # Directly mutate an in-memory copy to avoid touching blockchain.json.
        blockchain = Blockchain()
        if len(blockchain.blocks) < 2:
            raise RuntimeError("Run training first.")
        blockchain.blocks[1].data["verification_status"] = "TAMPERED"
        print(json.dumps({
            "test": "BLOCKCHAIN_TAMPER",
            "expected": "INVALID",
            "actual": "VALID" if blockchain.validate_chain() else "INVALID",
            "passed": not blockchain.validate_chain(),
        }, indent=2))
    if not args.model_tamper and not args.chain_tamper:
        parser.print_help()


if __name__ == "__main__":
    main()
