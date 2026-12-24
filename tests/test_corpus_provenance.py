"""Dependency-free provenance and strict production-preparation regressions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.corpus_provenance import read_json_document
from scripts.corpus_url_policy import load_url_policy
from scripts.prepare_corpus import prepare_corpus


class CorpusProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")
        return path

    def test_fingerprints_exact_parsed_file_bytes(self):
        path = self.root / "metadata.json"
        raw = b'{ "a":1 }\n'
        path.write_bytes(raw)
        parsed, digest = read_json_document(path)
        self.assertEqual(parsed, {"a": 1})
        self.assertEqual(digest["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            digest["git_blob_sha1"],
            hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest(),
        )
        path.write_bytes(b'{"a":1}\n')
        self.assertEqual(read_json_document(path)[0], parsed)
        self.assertNotEqual(read_json_document(path)[1], digest)

    def test_duplicate_keys_rejected_including_nested(self):
        path = self.root / "metadata.json"
        for raw in (b'{"a":1,"a":2}', b'{"a":{"b":1,"b":2}}'):
            with self.subTest(raw=raw):
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                    read_json_document(path)

    def test_preparation_binds_every_review_document(self):
        source = {
            "source_id": "fixture-source",
            "dataset_id": "example/fixture-only",
            "revision": "1" * 40,
            "config": "default",
            "split": "train",
            "category": "fixture",
            "access_status": "public",
            "license_status": "fixture",
            "dataset_license": "fixture-only",
            "required_fields": ["text"],
            "record_license_required": False,
            "allowed_record_licenses": [],
        }
        evidence = {
            "approval_id": "fixture-only",
            "reviewer": "fixture-only",
            "reviewed_at": "2026-12-20T00:00:00Z",
            "source_card_url": "https://example.invalid/card",
            "license_terms_url": "https://example.invalid/terms",
            "license_basis": "synthetic test only",
            "permitted_use": "synthetic test only",
            "decision_rationale": "synthetic test only",
            "evidence_snapshot_uri": "https://example.invalid/snapshot",
            "evidence_snapshot_sha256": "b" * 64,
        }
        registry = self.write("registry.json", {"schema_version": "fixture-registry", "sources": [source]})
        mixture = self.write("mixture.json", {
            "schema_version": "fixture-mixture",
            "unit": "utf8_bytes_equal_to_byte_tokenizer_tokens",
            "target_units": 64,
            "data_policy": {
                "minimum_record_bytes": 1,
                "global_split": {"train": 0.9, "validation": 0.05, "test": 0.05},
                "deduplication": "global exact",
            },
            "categories": [{
                "category": "fixture", "share_pct": 100, "target_bytes": 64,
                "allocations": [{"source_id": "fixture-source", "target_bytes": 64}],
            }],
        })
        approvals = self.write("approvals.json", {"approved_sources": [{
            **source, **evidence, "decision": "approved",
        }]})
        packet = self.write("packet.json", {
            "schema_version": "agi-corpus-source-review-decisions-v1",
            "source_registry_git_blob_sha1": read_json_document(registry)[1]["git_blob_sha1"],
            "mixture_git_blob_sha1": read_json_document(mixture)[1]["git_blob_sha1"],
            "active_sources": [{
                **source, "target_bytes": 64, "decision": "approved", "review": evidence,
            }],
            "excluded_sources": [],
        })
        inbox = self.root / "inbox"
        inbox.mkdir()
        (inbox / "fixture-source.jsonl").write_text(json.dumps({
            "source_id": "fixture-source", "document_id": "synthetic-fixture",
            "text": "合成训练测试数据 " * 20,
            "url": "https://example.com/synthetic-fixture",
        }) + "\n", encoding="utf-8")
        output = self.root / "toy-corpus.bin"
        # The production URL policy rejects unknown sources; add a local
        # fixture-only policy rather than weakening production validation.
        fixture_policy = self.write("url-policy.json", {
            "schema_version": "agi-corpus-source-url-policy-v1",
            "policy_version": "fixture-only",
            "sources": {"fixture-source": {
                "mode": "https_public_web_url", "require_url": True,
            }},
        })
        with patch("scripts.prepare_corpus.load_url_policy",
                   return_value=load_url_policy(fixture_policy)):
            manifest = prepare_corpus(
                inbox, output, self.root / "manifest.json",
                registry_path=registry, mixture_path=mixture, approvals_path=approvals,
                review_packet_path=packet,
            )
        self.assertEqual(manifest["source_url_policy_sha256"],
                         hashlib.sha256(fixture_policy.read_bytes()).hexdigest())
        self.assertEqual(len(output.read_bytes()), 64)
        self.assertEqual(manifest["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
        for field, path in (
            ("source_registry_sha256", registry),
            ("mixture_sha256", mixture),
            ("source_approvals_sha256", approvals),
            ("source_review_packet_sha256", packet),
        ):
            self.assertEqual(manifest[field], read_json_document(path)[1]["sha256"])
        self.assertEqual(
            manifest["source_review_packet_git_blob_sha1"], read_json_document(packet)[1]["git_blob_sha1"]
        )


if __name__ == "__main__":
    unittest.main()
