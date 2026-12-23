from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_corpus_staging import audit_staging
from scripts.validate_corpus_plan import APPROVALS, MIXTURE, REGISTRY, load_json


def _single_source_plan(
    tmp_path: Path, *, include_language: bool = True,
    source_id: str = "fineweb2_mandarin",
):
    registry = load_json(REGISTRY)
    mixture = load_json(MIXTURE)
    approvals = load_json(APPROVALS)
    source = next(row for row in registry["sources"] if row["source_id"] == source_id)
    registry = {"schema_version": registry["schema_version"], "sources": [source]}
    mixture = {
        "schema_version": mixture["schema_version"],
        "target_units": 100,
        "unit": mixture["unit"],
        "categories": [{
            "category": source["category"],
            "share_pct": 100,
            "target_bytes": 100,
            "allocations": [{"source_id": source["source_id"], "target_bytes": 100}],
        }],
    }
    approvals["approved_sources"] = [{
        "source_id": source["source_id"],
        "approval_id": "TEST-APPROVAL",
        "reviewer": "CI fixture",
        "reviewed_at": "2026-12-17",
        "license_basis": "synthetic test fixture",
        "permitted_use": "automated test only",
        "decision": "approved",
    }]
    registry_path = tmp_path / "registry.json"
    mixture_path = tmp_path / "mixture.json"
    approvals_path = tmp_path / "approvals.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    mixture_path.write_text(json.dumps(mixture), encoding="utf-8")
    approvals_path.write_text(json.dumps(approvals), encoding="utf-8")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    source_url = (
        "https://math.libretexts.org/source"
        if source_id == "commonpile_libretexts_math"
        else "https://docs.python.org/source"
    )
    row = {
        "source_id": source["source_id"],
        "document_id": "doc-1",
        "text": "语料质量检查。" * 20,
        "url": source_url,
        "license": "CC-BY-4.0",
        "source_metadata": {"url": source_url, "license": "CC-BY-4.0"},
    }
    if include_language:
        row["language"] = "cmn"
    (inbox / f'{source["source_id"]}.jsonl').write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return inbox, registry_path, mixture_path, approvals_path


def test_staging_audit_accepts_complete_approved_source(tmp_path: Path) -> None:
    inbox, registry, mixture, approvals = _single_source_plan(tmp_path)
    report = audit_staging(
        inbox, registry_path=registry, mixture_path=mixture, approvals_path=approvals
    )
    assert report["status"] == "ready_for_assembly_preflight"
    assert report["ready_source_count"] == 1
    assert report["assembly_performed"] is False


def test_staging_audit_reports_missing_required_language(tmp_path: Path) -> None:
    inbox, registry, mixture, approvals = _single_source_plan(tmp_path, include_language=False)
    report = audit_staging(
        inbox, registry_path=registry, mixture_path=mixture, approvals_path=approvals
    )
    assert report["status"] == "staging_incomplete"
    row = report["source_results"][0]
    assert row["status"] == "needs_repair"
    assert row["missing_fields"]["language"] == 1


def test_staging_audit_reports_all_sources_missing(tmp_path: Path) -> None:
    inbox = tmp_path / "empty-inbox"
    inbox.mkdir()
    report = audit_staging(inbox)
    assert report["status"] == "staging_incomplete"
    assert report["not_staged_source_count"] == 14
    assert report["ready_source_count"] == 0
    assert report["assembly_performed"] is False



def test_staging_audit_rejects_human_mapping_without_full_provenance(
    tmp_path: Path,
) -> None:
    inbox, registry, mixture, approvals = _single_source_plan(
        tmp_path, source_id="commonpile_libretexts_math"
    )
    source_id = "commonpile_libretexts_math"
    path = inbox / f"{source_id}.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row.update({
        "domain_label": "math_logic",
        "domain_label_method": "human_reviewed_authoritative_mapping_v1",
        "domain_label_confidence": 1.0,
        "domain_label_evidence": [{"field": "taxonomy_value", "value": "Mathematics"}],
        "domain_label_provenance": {"mapping_version": "map-v1"},
    })
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = audit_staging(
        inbox, registry_path=registry, mixture_path=mixture, approvals_path=approvals
    )
    assert report["status"] == "staging_incomplete"
    assert report["source_results"][0]["mapping_rejections"] == 1



def test_staging_audit_rejects_unknown_domain_label_method(
    tmp_path: Path,
) -> None:
    inbox, registry, mixture, approvals = _single_source_plan(
        tmp_path, source_id="commonpile_libretexts_math"
    )
    source_id = "commonpile_libretexts_math"
    path = inbox / f"{source_id}.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row.update({
        "domain_label": "math_logic",
        "domain_label_method": "guessed_from_title_v1",
        "domain_label_confidence": 1.0,
        "domain_label_evidence": [{"field": "title", "value": "Calculus"}],
    })
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = audit_staging(
        inbox, registry_path=registry, mixture_path=mixture, approvals_path=approvals
    )
    assert report["status"] == "staging_incomplete"
    assert report["source_results"][0]["domain_rejections"] == 1



def test_staging_audit_rejects_lookalike_official_source_hostname(tmp_path: Path) -> None:
    inbox, registry, mixture, approvals = _single_source_plan(
        tmp_path, source_id="commonpile_libretexts_math"
    )
    path = inbox / "commonpile_libretexts_math.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    lookalike = "https://math.libretexts.org.evil.example/source"
    row["url"] = lookalike
    row["source_metadata"]["url"] = lookalike
    path.write_text(json.dumps(row, ensure_ascii=False) + "\\n", encoding="utf-8")

    report = audit_staging(
        inbox, registry_path=registry, mixture_path=mixture, approvals_path=approvals
    )
    result = report["source_results"][0]
    assert report["status"] == "staging_incomplete"
    assert result["url_rejections"] == 1
    assert result["url_rejection_reasons"] == {"host_not_allowed": 1}
