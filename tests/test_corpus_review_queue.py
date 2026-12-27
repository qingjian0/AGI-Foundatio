"""Approval accounting tests with isolated in-memory records."""

import unittest

from scripts.validate_corpus_plan import validate_plan


class ReviewQueueTests(unittest.TestCase):
    def setUp(self):
        self.registry = {"sources": [
            {"source_id": key, "category": "text", "revision": "a" * 40,
             "access_status": "public"} for key in ("a", "b")
        ]}
        self.mixture = {
            "unit": "utf8_bytes_equal_to_byte_tokenizer_tokens",
            "target_units": 30,
            "categories": [{
                "category": "text", "target_bytes": 30, "share_pct": 100,
                "allocations": [{"source_id": "a", "target_bytes": 10},
                                {"source_id": "b", "target_bytes": 20}],
            }],
        }
        self.rows = [
            {"source_id": key, "approval_id": key, "decision": "approved",
             "reviewer": "fixture", "reviewed_at": "2026-12-19",
             "license_basis": "fixture", "permitted_use": "test only"}
            for key in ("a", "b")
        ]

    def audit(self):
        return validate_plan(
            self.registry, self.mixture, {"approved_sources": self.rows}, strict_approved=True
        )

    def test_complete(self):
        result = self.audit()
        self.assertEqual(result["status"], "valid_and_approved")
        self.assertEqual(result["review_queue"], [])

    def test_invalid_and_missing_are_distinct(self):
        self.rows.pop()
        self.rows[0]["reviewer"] = "  "
        result = self.audit()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["approved_source_count"], 0)
        self.assertEqual(result["invalid_source_approvals"], ["a"])
        self.assertEqual(result["pending_source_approvals"], ["b"])
        self.assertEqual([r["source_id"] for r in result["review_queue"]], ["b", "a"])

    def test_reused_id(self):
        self.rows[1]["approval_id"] = "a"
        result = self.audit()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["approved_source_count"], 0)

    def test_duplicate_source(self):
        self.rows.append(dict(self.rows[0]))
        self.assertEqual(self.audit()["invalid_source_approvals"], ["a"])

    def test_inactive_source(self):
        self.rows.append(dict(self.rows[0], source_id="c", approval_id="c"))
        result = self.audit()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["inactive_source_approvals"], ["c"])
