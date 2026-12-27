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

def test_reversible_jsonl_preserves_layout_and_binds_profile(tmp_path, monkeypatch):
    import hashlib
    import struct
    import sys

    import pytest

    from agi_ai.reversible_codec import PROFILE_SCHEMA, escape, unescape
    from scripts import encode_corpus
    from scripts.pretrain_lm100m import make_flat_resume_contract

    text = " \t def f():\r\n    return '中▁\ue000'  \r\n "
    samples = [text, "plain line", " ", "def f():\nreturn 1\n"]
    base = tmp_path / "pilot"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter([escape(value) for value in samples]),
        model_prefix=str(base), vocab_size=512, model_type="bpe",
        byte_fallback=True, hard_vocab_limit=False, num_threads=1, minloglevel=2,
        normalization_rule_name="identity", add_dummy_prefix=False,
        remove_extra_whitespaces=False, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    )
    model = base.with_suffix(".model")
    tokenizer = spm.SentencePieceProcessor(model_file=str(model))
    profile = tmp_path / "profile.json"
    profile_data = {
        "schema_version": PROFILE_SCHEMA,
        "tokenizer_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "vocab_size": tokenizer.get_piece_size(),
    }
    profile.write_text(json.dumps(profile_data), encoding="utf-8")
    input_file = tmp_path / "train.jsonl"
    input_file.write_text(json.dumps({"text": text, "split": "train"}) + "\n", encoding="utf-8")
    output = tmp_path / "tokens.bin"
    manifest_path = tmp_path / "tokens.json"
    monkeypatch.setattr(sys, "argv", [
        "encode_corpus", "--input", str(input_file), "--tokenizer", str(model),
        "--reversible-profile", str(profile), "--output", str(output),
        "--manifest", str(manifest_path), "--storage-format", "raw-int32",
    ])
    encode_corpus.main()
    ids = [value for (value,) in struct.iter_unpack("<i", output.read_bytes())]
    assert ids[-1] == tokenizer.eos_id()
    assert unescape(tokenizer.decode(ids[:-1])) == text
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["tokenizer_profile_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
    make_flat_resume_contract(profile, model, manifest, None)
    manifest.pop("tokenizer_profile_sha256")
    with pytest.raises(ValueError, match="manifest tokenizer profile SHA-256 mismatch"):
        make_flat_resume_contract(profile, model, manifest, None)
    profile_data["tokenizer_sha256"] = "0" * 64
    profile.write_text(json.dumps(profile_data), encoding="utf-8")
    before = output.read_bytes()
    with pytest.raises(ValueError, match="profile tokenizer SHA-256 mismatch"):
        encode_corpus.main()
    assert output.read_bytes() == before
