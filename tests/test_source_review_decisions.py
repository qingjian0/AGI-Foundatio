"""Evidence-review contract tests; all approvals are synthetic and kept in memory."""
import unittest
from copy import deepcopy

from scripts.validate_source_review_decisions import (
    APPROVALS,
    MIXTURE,
    PACKET,
    REGISTRY,
    git_blob_sha1,
    read_json,
    validate_packet,
)


class SourceReviewDecisionTests(unittest.TestCase):
    def setUp(self):
        self.registry = read_json(REGISTRY)
        self.mixture = read_json(MIXTURE)
        self.packet = read_json(PACKET)
        self.approvals = read_json(APPROVALS)
        self.approvals["approved_sources"] = []
        # Use the pinned source layout, not any actual human approvals.
        for index, row in enumerate(self.packet["active_sources"]):
            row["decision"] = "approved"
            evidence = {
                "approval_id": f"synthetic-fixture-{index}",
                "reviewer": "fixture-only",
                "reviewed_at": "2026-12-20T00:00:00Z",
                "source_card_url": "https://example.invalid/card",
                "license_terms_url": "https://example.invalid/terms",
                "license_basis": "synthetic fixture, no real approval",
                "permitted_use": "synthetic fixture only",
                "decision_rationale": "synthetic fixture",
                "evidence_snapshot_uri": "https://example.invalid/evidence",
                "evidence_snapshot_sha256": "a" * 64,
                "record_license_basis": "synthetic fixture",
            }
            row["review"] = evidence
            approval = dict(evidence)
            approval.update({
                key: row[key]
                for key in ("source_id", "dataset_id", "revision", "config", "split", "decision")
            })
            self.approvals["approved_sources"].append(approval)

    def validate(self, strict=True):
        return validate_packet(
            self.registry,
            self.mixture,
            self.packet,
            self.approvals,
            registry_blob_sha1=git_blob_sha1(REGISTRY),
            mixture_blob_sha1=git_blob_sha1(MIXTURE),
            strict_approved=strict,
        )

    def assert_invalid_field(self, field):
        result = self.validate()
        self.assertEqual(result["status"], "invalid")
        self.assertIn(
            field,
            {
                value
                for row in result["review_queue"]
                for value in row["missing_or_inconsistent_fields"]
            },
        )

    def test_full_template_approval_uses_outer_decision(self):
        self.assertNotIn("decision", self.packet["active_sources"][0]["review"])
        result = self.validate()
        self.assertEqual(result["status"], "all_active_sources_approved")
        self.assertEqual(result["approved_source_count"], result["active_source_count"])
        self.assertEqual(result["active_source_count"], 14)

    def test_manifest_decision_mismatch_rejected(self):
        for value in ("pending", "rejected", "deferred", None):
            with self.subTest(value=value):
                self.approvals["approved_sources"][0]["decision"] = value
                self.assert_invalid_field("approvals-v1.json:decision")

    def test_missing_manifest_decision_rejected(self):
        del self.approvals["approved_sources"][0]["decision"]
        self.assert_invalid_field("approvals-v1.json:decision")

    def test_pending_row_cannot_carry_approval_even_without_strict_mode(self):
        self.packet["active_sources"][0]["decision"] = "pending"
        result = self.validate(strict=False)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("approvals-v1.json:decision-not-approved", {
            field for row in result["review_queue"]
            for field in row["missing_or_inconsistent_fields"]
        })

    def test_pending_row_without_approval_remains_pending(self):
        self.packet["active_sources"][0]["decision"] = "pending"
        self.approvals["approved_sources"].pop(0)
        self.assertEqual(self.validate(strict=False)["status"], "valid_pending_review")
        self.assertEqual(self.validate(strict=True)["status"], "invalid")

    def test_required_approval_cannot_be_missing(self):
        self.approvals["approved_sources"].pop(0)
        self.assert_invalid_field("approvals-v1.json entry")

    def test_pin_and_evidence_tampering_rejected(self):
        for field, value in (
            ("revision", "0" * 40),
            ("evidence_snapshot_sha256", "b" * 64),
        ):
            with self.subTest(field=field):
                approval = self.approvals["approved_sources"][0]
                original = approval[field]
                approval[field] = value
                self.assert_invalid_field("approvals-v1.json:" + field)
                approval[field] = original

    def test_duplicate_and_excluded_approval_rejected(self):
        duplicate = deepcopy(self.approvals["approved_sources"][0])
        self.approvals["approved_sources"].append(duplicate)
        self.assertEqual(self.validate()["status"], "invalid")
        self.approvals["approved_sources"].pop()
        duplicate["source_id"] = self.packet["excluded_sources"][0]["source_id"]
        self.approvals["approved_sources"].append(duplicate)
        result = self.validate()
        self.assertEqual(result["status"], "invalid")
        self.assertIn(duplicate["source_id"], result["inactive_approval_ids"])


if __name__ == "__main__":
    unittest.main()
