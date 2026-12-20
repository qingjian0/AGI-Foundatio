from __future__ import annotations

from scripts.render_source_review_dashboard import build_dashboard


def test_dashboard_reports_pending_sources_and_required_record_filtering() -> None:
    decisions = {
        "active_sources": [
            {
                "source_id": "web_a", "dataset_id": "org/web-a", "revision": "rev-a",
                "config": "default", "split": "train", "category": "english",
                "target_bytes": 75, "license_status": "upstream_review",
                "dataset_license": "odc-by", "record_license_required": False,
                "allowed_record_licenses": [], "required_fields": ["text", "url"],
                "required_domain_label": None, "decision": "pending",
                "review": {
                    "source_card_url": "https://example.com/card",
                    "license_terms_url": "https://example.com/terms",
                    "license_basis": "Evidence note only.",
                    "permitted_use": "Pending review.",
                    "evidence_snapshot_uri": "https://example.com/evidence.md",
                    "evidence_snapshot_sha256": "a" * 64,
                },
            },
            {
                "source_id": "code_b", "dataset_id": "org/code-b", "revision": "rev-b",
                "config": "default", "split": "train", "category": "code",
                "target_bytes": 25, "license_status": "per_record_required",
                "dataset_license": "per_document", "record_license_required": True,
                "allowed_record_licenses": ["mit"], "required_fields": ["text", "metadata.license"],
                "required_domain_label": None, "decision": "pending", "review": {},
            },
        ],
        "excluded_sources": [{"source_id": "reserve_x", "ingest_status": "reserve_only",
                             "license_status": "review", "reason": "not in mixture"}],
    }
    registry = {
        "sources": [
            {key: row[key] for key in ("source_id", "dataset_id", "revision", "config", "split", "category")}
            for row in decisions["active_sources"]
        ]
    }
    approvals = {"approved_sources": []}
    markdown, summary = build_dashboard(decisions, registry, approvals, as_of="2026-12-20")

    assert summary["active_sources"] == 2
    assert summary["approved"] == 0
    assert summary["pending"] == 2
    assert summary["target_bytes"] == 100
    assert summary["category_bytes"] == {"code": 25, "english": 75}
    assert summary["release_ready"] is False
    assert "record_license_basis" in summary["missing_review_fields_by_source"]["code_b"]
    assert "RESERVE" not in markdown
    assert "reserve_x" in markdown
    assert "does not approve" in markdown.lower()
    assert "50.00%" in markdown or "75.00%" in markdown


def test_dashboard_detects_registry_mismatch_and_orphan_approval() -> None:
    decisions = {
        "active_sources": [{
            "source_id": "src", "dataset_id": "org/data", "revision": "pin-a",
            "config": "default", "split": "train", "category": "code",
            "target_bytes": 1, "decision": "pending", "record_license_required": False,
            "review": {"approval_id": ""},
        }],
        "excluded_sources": [],
    }
    registry = {"sources": [{
        "source_id": "src", "dataset_id": "org/data", "revision": "pin-b",
        "config": "default", "split": "train", "category": "code",
    }]}
    approvals = {"approved_sources": [{"source_id": "src", "approval_id": "orphan"}]}
    _, summary = build_dashboard(decisions, registry, approvals)
    assert summary["release_ready"] is False
    assert any("revision differs" in error for error in summary["consistency_errors"])
    assert any("approval record exists" in error for error in summary["consistency_errors"])


def test_dashboard_refuses_duplicate_active_source_ids() -> None:
    row = {"source_id": "same"}
    decisions = {"active_sources": [row, dict(row)], "excluded_sources": []}
    try:
        build_dashboard(decisions, {"sources": []}, {"approved_sources": []})
    except ValueError as error:
        assert "unique source_id" in str(error)
    else:
        raise AssertionError("duplicate active source IDs must be rejected")
