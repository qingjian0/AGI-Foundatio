"""Audit staged JSONL source coverage and required metadata before corpus assembly."""
from __future__ import annotations

import argparse
import json
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.prepare_corpus import canonical_license, normalize_text
    from scripts.verify_hf_staging import verify_export_manifest
    from scripts.validate_corpus_plan import APPROVALS, MIXTURE, REGISTRY, load_json, validate_plan
    from scripts.corpus_url_policy import load_url_policy, validate_record_url
except ModuleNotFoundError:
    from prepare_corpus import canonical_license, normalize_text
    from verify_hf_staging import verify_export_manifest
    from validate_corpus_plan import APPROVALS, MIXTURE, REGISTRY, load_json, validate_plan
    from corpus_url_policy import load_url_policy, validate_record_url


ALLOWED_DOMAIN_LABEL_METHODS = {
    "upstream_declared_v1",
    "explicit_taxonomy_metadata_v1",
    "human_reviewed_authoritative_mapping_v1",
}


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("source_metadata") or row.get("metadata") or row.get("meta") or {}
    return value if isinstance(value, dict) else {}


def _field_present(row: dict[str, Any], field: str) -> bool:
    metadata = _metadata(row)
    if field == "text":
        return isinstance(row.get("text"), str) and bool(normalize_text(row["text"]))
    if field == "id":
        return bool(row.get("document_id") or row.get("id"))
    if field == "url":
        return bool(row.get("url") or metadata.get("url"))
    if field == "language":
        return bool(row.get("language") or metadata.get("language"))
    if field == "score":
        return row.get("score") is not None or metadata.get("score") is not None
    if field == "metadata":
        return bool(metadata)
    if field == "metadata.license":
        return bool(row.get("license") or metadata.get("license"))
    if field == "metadata.url":
        return bool(row.get("url") or metadata.get("url"))
    return bool(row.get(field))


def audit_staging(
    inbox: Path,
    *,
    registry_path: Path = REGISTRY,
    mixture_path: Path = MIXTURE,
    approvals_path: Path = APPROVALS,
    require_export_manifest: bool | None = None,
) -> dict[str, Any]:
    url_policy, url_policy_sha256 = load_url_policy()
    registry = load_json(registry_path)
    mixture = load_json(mixture_path)
    approvals = load_json(approvals_path)
    plan = validate_plan(registry, mixture, approvals)
    source_map = {row["source_id"]: row for row in registry["sources"]}
    allocations = {
        item["source_id"]: (category["category"], int(item["target_bytes"]))
        for category in mixture["categories"]
        for item in category["allocations"]
    }
    if require_export_manifest is None:
        require_export_manifest = (registry_path, mixture_path, approvals_path) == (REGISTRY, MIXTURE, APPROVALS)
    results: list[dict[str, Any]] = []
    for source_id, (category, quota) in sorted(allocations.items()):
        source = source_map[source_id]
        path = inbox / f"{source_id}.jsonl"
        if not path.is_file():
            results.append({
                "source_id": source_id, "category": category, "target_bytes": quota,
                "status": "not_staged", "records": 0, "text_bytes": 0,
                "invalid_json": 0, "invalid_records": 0, "missing_fields": {}, "url_rejections": 0, "url_rejection_reasons": {},
            })
            continue
        export_report = None
        if require_export_manifest or path.with_suffix(path.suffix + ".manifest.json").exists():
            try:
                export_report = verify_export_manifest(path, source, approvals)
            except (OSError, ValueError, TypeError, KeyError) as error:
                results.append({
                    "source_id": source_id, "category": category, "target_bytes": quota,
                    "status": "needs_repair", "records": 0, "text_bytes": 0,
                    "export_manifest_error": str(error),
                })
                continue
        records = 0
        text_bytes = 0
        invalid_json = 0
        invalid_records = 0
        missing: Counter[str] = Counter()
        license_rejections = 0
        url_rejections = 0
        url_rejection_reasons: Counter[str] = Counter()
        url_host_counts: Counter[str] = Counter()
        domain_rejections = 0
        mapping_rejections = 0
        audit_hash = hashlib.sha256()
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                audit_hash.update(raw)
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    invalid_json += 1
                    continue
                if not isinstance(row, dict):
                    invalid_records += 1
                    continue
                records += 1
                url_ok, url_reason, url_host = validate_record_url(source_id, row, url_policy)
                if not url_ok:
                    url_rejections += 1
                    url_rejection_reasons[url_reason] += 1
                elif url_host:
                    url_host_counts[url_host] += 1
                if row.get("source_id") != source_id:
                    missing["source_id"] += 1
                for field in source.get("required_fields", []):
                    if not _field_present(row, field):
                        missing[field] += 1
                text = row.get("text")
                if not isinstance(text, str) or not normalize_text(text):
                    invalid_records += 1
                    continue
                text_bytes += len(normalize_text(text).encode("utf-8"))
                if source.get("record_license_required"):
                    allowed = {canonical_license(value) for value in source.get("allowed_record_licenses", [])}
                    if canonical_license(row.get("license")) not in allowed:
                        license_rejections += 1
                method = row.get("domain_label_method")
                if method == "human_reviewed_authoritative_mapping_v1":
                    provenance = row.get("domain_label_provenance")
                    required_provenance = (
                        "canonical_url", "taxonomy_authority", "taxonomy_value",
                        "mapping_method", "reviewer_id", "reviewed_at",
                        "mapping_version", "evidence_note", "record_id",
                    )
                    if (
                        not isinstance(provenance, dict)
                        or any(not provenance.get(field) for field in required_provenance)
                        or provenance.get("mapping_method") != method
                        or provenance.get("record_id") != str(
                            row.get("document_id") or row.get("id") or ""
                        )
                        or provenance.get("canonical_url") != row.get("url")
                    ):
                        mapping_rejections += 1
                required_domain = source.get("required_domain_label")
                if required_domain:
                    evidence = row.get("domain_label_evidence")
                    confidence = row.get("domain_label_confidence")
                    method = row.get("domain_label_method")
                    auditable_label = (
                        row.get("domain_label") == required_domain
                        and method in ALLOWED_DOMAIN_LABEL_METHODS
                        and isinstance(confidence, (int, float)) and confidence >= 0.8
                        and isinstance(evidence, list) and bool(evidence)
                    )
                    if not auditable_label:
                        domain_rejections += 1
        missing_count = sum(missing.values())
        issues = (
            invalid_json + invalid_records + missing_count + license_rejections + url_rejections
            + domain_rejections + mapping_rejections
        )
        if export_report is not None and audit_hash.hexdigest() != export_report["staging_sha256"]:
            issues += 1
            export_report = {"error": "staging changed after verification"}
        status = "ready_for_quota_assembly" if text_bytes >= quota and issues == 0 else "needs_repair"
        results.append({
            "source_id": source_id, "category": category, "target_bytes": quota,
            "status": status, "records": records, "text_bytes": text_bytes,
            "quota_coverage_pct": round(100.0 * text_bytes / quota, 4) if quota else 0.0,
            "invalid_json": invalid_json, "invalid_records": invalid_records,
            "missing_fields": dict(sorted(missing.items())),
            "license_rejections": license_rejections, "url_rejections": url_rejections, "url_rejection_reasons": dict(sorted(url_rejection_reasons.items())), "url_host_counts": dict(sorted(url_host_counts.items())), "domain_rejections": domain_rejections,
            "mapping_rejections": mapping_rejections,
            "export_verification": export_report,
        })
    missing_sources = sum(row["status"] == "not_staged" for row in results)
    repair_sources = sum(row["status"] == "needs_repair" for row in results)
    ready_sources = sum(row["status"] == "ready_for_quota_assembly" for row in results)
    status = "ready_for_assembly_preflight" if ready_sources == len(results) and not plan["errors"] and plan["pending_source_approval_count"] == 0 else "staging_incomplete"
    return {
        "report_version": "agi-corpus-staging-audit-v1",
        "status": status,
        "target_bytes": int(mixture["target_units"]),
        "active_source_count": len(results),
        "not_staged_source_count": missing_sources,
        "needs_repair_source_count": repair_sources,
        "ready_source_count": ready_sources,
        "plan_status": plan["status"], "source_url_policy_version": url_policy["policy_version"], "source_url_policy_sha256": url_policy_sha256,
        "approval_count": plan["approved_source_count"],
        "pending_approval_count": plan["pending_source_approval_count"],
        "source_results": results,
        "assembly_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_staging(args.inbox)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "ready_sources": report["ready_source_count"],
        "not_staged_sources": report["not_staged_source_count"],
        "needs_repair_sources": report["needs_repair_source_count"],
        "assembly_performed": False,
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "ready_for_assembly_preflight":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
