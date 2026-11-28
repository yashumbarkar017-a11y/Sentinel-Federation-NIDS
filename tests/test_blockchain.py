import json
import os
import tempfile
import unittest

from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry


class BlockchainTests(unittest.TestCase):
    def test_genesis_and_linking(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "chain.json")
            chain = Blockchain(path=path)
            chain.add_block({"event": "FL_UPDATE", "round": 1, "client_id": 1, "update_hash": "abc"})
            chain.add_block({"event": "GLOBAL_MODEL", "round": 1, "global_model_hash": "def"})
            self.assertTrue(chain.validate_chain())
            self.assertEqual(chain.blocks[1].previous_hash, chain.blocks[0].hash)
            self.assertEqual(chain.blocks[2].previous_hash, chain.blocks[1].hash)

    def test_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "chain.json")
            chain = Blockchain(path=path)
            chain.add_block({"event": "FL_UPDATE", "round": 1, "client_id": 1, "update_hash": "abc"})
            chain.blocks[1].data["update_hash"] = "modified"
            self.assertFalse(chain.validate_chain())

    def test_model_hash_verification(self):
        with tempfile.TemporaryDirectory() as td:
            chain = Blockchain(path=os.path.join(td, "chain.json"))
            model = os.path.join(td, "model.bin")
            with open(model, "wb") as f:
                f.write(b"legitimate-model")
            registry = ModelRegistry(chain)
            registry.register_model(model, "global-v1", 1)
            self.assertTrue(registry.verify_model(model)["verified"])
            with open(model, "ab") as f:
                f.write(b"-tampered")
            self.assertEqual(registry.verify_model(model)["status"], "TAMPERED")


if __name__ == "__main__":
    unittest.main()
