"""Smoke-test the pilot verifier with a tiny local fixture, no network needed."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import sentencepiece as spm
import torch

from agi_ai.lm100m.model import AGI100MLM, LMConfig
from scripts.verify_native_pilot import load_bundle, probe


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PilotVerifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        corpus = cls.base / "toy.txt"
        corpus.write_text("python model train data\nverify tokens and weights\n" * 4)
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(cls.base / "tokenizer"), vocab_size=32,
            model_type="bpe", hard_vocab_limit=False, num_threads=1, minloglevel=2,
        )
        token = cls.base / "tokenizer.model"
        pieces = spm.SentencePieceProcessor(model_file=str(token)).get_piece_size()
        config = LMConfig(vocab_size=pieces, max_seq_len=32, n_layers=1, hidden_size=32,
                          n_heads=4, ffn_hidden_size=64)
        model = AGI100MLM(config)
        weights = cls.base / "model-weights-fp32.pt"
        torch.save(model.state_dict(), weights)
        cls.report = {
            "kind": "short_private_technical_pilot_not_model_quality",
            "model_weights_sha256": digest(weights), "tokenizer_sha256": digest(token),
            "parameters": model.trainable_parameter_count(), "vocabulary": pieces,
        }
        (cls.base / "model-config.json").write_text(json.dumps(vars(config)))

    def setUp(self):
        (self.base / "run.json").write_text(json.dumps(self.report))

    def test_model_load_and_generation(self):
        model, sp, report = load_bundle(self.base, torch.device("cpu"))
        self.assertEqual(model.trainable_parameter_count(), report["parameters"])
        self.assertEqual(probe(model, sp, "python", 0, torch.device("cpu")), [])
        self.assertLessEqual(len(probe(model, sp, "python", 3, torch.device("cpu"))), 3)

    def test_bad_hash_rejected(self):
        changed = dict(self.report, model_weights_sha256="0" * 64)
        (self.base / "run.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_bundle(self.base, torch.device("cpu"))

    def test_mismatched_vocabulary_rejected(self):
        changed = dict(self.report, vocabulary=self.report["vocabulary"] + 1)
        (self.base / "run.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "vocabulary do not match"):
            load_bundle(self.base, torch.device("cpu"))
