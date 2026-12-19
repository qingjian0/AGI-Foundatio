"""Guard review packet export and reimport using a synthetic long document."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_acquired_mixture_audit import export_packets
from scripts.merge_human_audit_annotations import load_annotations, merge_annotations


class PacketRoundTrip(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = self.root / "sample.jsonl"
        self.row = {
            "document_id": "demo",
            "text": "字" * 221656,
            "source": {"source_id": "fixture", "config": None, "dataset_revision": "a" * 40},
            "audit_stratum": "math-logic|fixture|default-config",
            "primary_category": "math-logic",
            "audit_sampling_weight": 1,
        }

    def export(self):
        self.sample.write_text(json.dumps(self.row) + "\n", encoding="utf-8")
        export_packets(self.sample, self.root)

    def test_long_default_config_round_trip(self):
        self.export()
        before = csv.field_size_limit()
        annotations = load_annotations(self.root / "reviewer-a-600.csv")
        self.assertEqual(csv.field_size_limit(), before)
        rows, report = merge_annotations([self.row], annotations, False)
        self.assertEqual(rows[0]["text"], self.row["text"])
        self.assertIsNone(rows[0]["source"]["config"])
        self.assertEqual(report["unmatched_source_records"], 0)
        self.assertFalse(report["complete"])
        with self.assertRaisesRegex(ValueError, "complete audit required"):
            merge_annotations([self.row], annotations, True)

    def test_null_does_not_hide_stratum_mismatch(self):
        self.row["audit_stratum"] = "math-logic|other|default-config"
        with self.assertRaisesRegex(ValueError, "source.config"):
            self.export()

    def test_missing_config_rejected(self):
        del self.row["source"]["config"]
        with self.assertRaisesRegex(ValueError, "source.config"):
            self.export()
