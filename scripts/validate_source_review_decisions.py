"""Validate human corpus-source decisions against the pinned registry and byte mixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "corpus/source-registry-v1.json"
MIXTURE = ROOT / "corpus/mixture-v1.json"
PACKET = ROOT / "corpus/source-review-decisions-v1.json"
APPROVALS = ROOT / "corpus/approvals-v1.json"
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PIN_FIELDS = (
    "dataset_id", "revision", "config", "split", "category", "license_status",
    "dataset_license", "record_license_required", "allowed_record_licenses",
    "required_fields", "required_domain_label",
)
APPROVED_FIELDS = (
    "approval_id", "reviewer", "reviewed_at", "source_card_url",
    "license_terms_url", "license_basis", "permitted_use", "decision_rationale",
    "evidence_snapshot_uri", "evidence_snapshot_sha256",
)
NONAPPROVED_FIELDS = (
    "reviewer", "reviewed_at", "source_card_url", "license_terms_url",
    "decision_rationale", "evidence_snapshot_uri", "evidence_snapshot_sha256",
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("cannot read JSON file {}: {}".format(path, error)) from error
    if not isinstance(data, dict):
        raise TypeError("{} must contain a JSON object".format(path))
    return data


def git_blob_sha1(path: Path) -> str:
    payload = path.read_bytes()
    header = "blob {}\0".format(len(payload)).encode("ascii")
    return hashlib.sha1(header + payload).hexdigest()


def is_nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_https_url(value: Any) -> bool:
    if not is_nonempty(value):
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme == "https" and bool(parsed.netloc)


def is_iso_datetime(value: Any) -> bool:
    if not is_nonempty(value):
        return False
    try:
        datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate_packet(
    registry: dict[str, Any],
    mixture: dict[str, Any],
    packet: dict[str, Any],
    approvals: dict[str, Any],
    *,
    registry_blob_sha1: str,
    mixture_blob_sha1: str,
    strict_approved: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    pending: list[str] = []
    invalid: list[str] = []
    approved: list[str] = []
    queue: list[dict[str, Any]] = []

    if packet.get("schema_version") != "agi-corpus-source-review-decisions-v1":
        errors.append("unsupported source-review packet schema")
    if packet.get("source_registry_git_blob_sha1") != registry_blob_sha1:
        errors.append("packet source-registry fingerprint is stale")
    if packet.get("mixture_git_blob_sha1") != mixture_blob_sha1:
        errors.append("packet mixture fingerprint is stale")

    sources = registry.get("sources", [])
    source_map = {
        source.get("source_id"): source
        for source in sources
        if isinstance(source, dict) and is_nonempty(source.get("source_id"))
    }
    if len(source_map) != len(sources):
        errors.append("source registry contains missing or duplicate source IDs")

    allocations: dict[str, tuple[str, int]] = {}
    for category in mixture.get("categories", []):
        for allocation in category.get("allocations", []):
            source_id = allocation.get("source_id")
            if source_id in allocations:
                errors.append("mixture contains duplicate source allocation: {}".format(source_id))
                continue
            allocations[source_id] = (category.get("category", ""), int(allocation.get("target_bytes", 0)))

    active_rows = packet.get("active_sources", [])
    packet_active = {
        row.get("source_id"): row
        for row in active_rows
        if isinstance(row, dict) and is_nonempty(row.get("source_id"))
    }
    if len(packet_active) != len(active_rows):
        errors.append("packet active source IDs must be unique and non-empty")
    if set(packet_active) != set(allocations):
        errors.append("packet active source IDs do not exactly match mixture allocations")

    expected_excluded = set(source_map) - set(allocations)
    excluded_rows = packet.get("excluded_sources", [])
    packet_excluded = {
        row.get("source_id"): row
        for row in excluded_rows
        if isinstance(row, dict) and is_nonempty(row.get("source_id"))
    }
    if len(packet_excluded) != len(excluded_rows):
        errors.append("packet excluded source IDs must be unique and non-empty")
    if set(packet_excluded) != expected_excluded:
        errors.append("packet excluded source IDs do not match non-mixture registry sources")
    for source_id in sorted(expected_excluded):
        row = packet_excluded.get(source_id)
        source = source_map[source_id]
        if row is None:
            continue
        for field in ("dataset_id", "revision", "config", "split", "category", "access_status", "license_status"):
            if row.get(field) != source.get(field):
                errors.append("excluded source {} has stale {}".format(source_id, field))
        if row.get("reason") != source.get("notes"):
            errors.append("excluded source {} reason differs from source registry".format(source_id))
        expected_status = "quarantined" if "quarantine" in source_id else "reserve_only"
        if row.get("ingest_status") != expected_status:
            errors.append("excluded source {} has invalid ingest_status".format(source_id))

    approval_rows = approvals.get("approved_sources", [])
    approval_map = {
        row.get("source_id"): row
        for row in approval_rows
        if isinstance(row, dict) and is_nonempty(row.get("source_id"))
    }
    if len(approval_map) != len(approval_rows):
        errors.append("approval manifest source IDs must be unique and non-empty")

    for source_id, (category, quota) in sorted(allocations.items()):
        source = source_map.get(source_id)
        row = packet_active.get(source_id)
        if source is None or row is None:
            continue
        mismatches = []
        expected = dict(source)
        expected["category"] = category
        expected["target_bytes"] = quota
        for field in PIN_FIELDS + ("target_bytes",):
            expected_value = expected.get(field)
            if field == "required_domain_label" and expected_value is None:
                expected_value = None
            if row.get(field) != expected_value:
                mismatches.append(field)
        review = row.get("review")
        if not isinstance(review, dict):
            review = {}
            mismatches.append("review")
        decision = row.get("decision")
        missing: list[str] = []
        if decision not in {"pending", "approved", "rejected", "deferred"}:
            missing.append("decision")
        elif decision == "pending":
            pending.append(source_id)
            if source_id in approval_map:
                missing.append("approvals-v1.json:decision-not-approved")
            # Evidence may be collected before a reviewer makes a decision. Validate
            # any supplied evidence pointers so malformed partial records cannot pass.
            for field in ("source_card_url", "license_terms_url"):
                if is_nonempty(review.get(field)) and not is_https_url(review.get(field)):
                    missing.append(field + ":https")
            snapshot_uri = review.get("evidence_snapshot_uri")
            snapshot_sha256 = review.get("evidence_snapshot_sha256")
            if is_nonempty(snapshot_uri) or is_nonempty(snapshot_sha256):
                if not is_https_url(snapshot_uri):
                    missing.append("evidence_snapshot_uri:https")
                if not SHA256_RE.fullmatch(str(snapshot_sha256 or "")):
                    missing.append("evidence_snapshot_sha256:sha256")
        else:
            required = APPROVED_FIELDS if decision == "approved" else NONAPPROVED_FIELDS
            missing = [field for field in required if not is_nonempty(review.get(field))]
            if not is_iso_datetime(review.get("reviewed_at")):
                missing.append("reviewed_at:ISO-8601")
            for field in ("source_card_url", "license_terms_url", "evidence_snapshot_uri"):
                if not is_https_url(review.get(field)):
                    missing.append(field + ":https")
            if not SHA256_RE.fullmatch(str(review.get("evidence_snapshot_sha256", ""))):
                missing.append("evidence_snapshot_sha256:sha256")
            if decision == "approved" and source.get("record_license_required") and not is_nonempty(review.get("record_license_basis")):
                missing.append("record_license_basis")
            if decision == "approved":
                manifest_row = approval_map.get(source_id)
                if manifest_row is None:
                    missing.append("approvals-v1.json entry")
                else:
                    approval_fields = (
                        "approval_id", "reviewer", "reviewed_at", "license_basis",
                        "permitted_use", "source_card_url",
                        "license_terms_url", "decision_rationale",
                        "evidence_snapshot_uri", "evidence_snapshot_sha256",
                    )
                    if source.get("record_license_required"):
                        approval_fields += ("record_license_basis",)
                    # The review decision belongs to the packet row, not its evidence object.
                    if manifest_row.get("decision") != decision:
                        missing.append("approvals-v1.json:decision")
                    for field in approval_fields:
                        if manifest_row.get(field) != review.get(field):
                            missing.append("approvals-v1.json:" + field)
                    for field in ("dataset_id", "revision", "config", "split"):
                        if manifest_row.get(field) != expected.get(field):
                            missing.append("approvals-v1.json:" + field)
                approved.append(source_id)
            else:
                if source_id in approval_map:
                    missing.append("approvals-v1.json:decision-not-approved")
                pending.append(source_id)
        if mismatches or missing:
            invalid.append(source_id)
        if decision != "approved" or mismatches or missing:
            queue.append({
                "source_id": source_id,
                "category": category,
                "target_bytes": quota,
                "decision": decision if decision in {"pending", "approved", "rejected", "deferred"} else "invalid",
                "pin_mismatches": mismatches,
                "missing_or_inconsistent_fields": sorted(set(missing)),
            })

    inactive_approvals = sorted(set(approval_map) - set(allocations))
    if inactive_approvals:
        errors.append("approvals manifest contains inactive sources: " + ", ".join(inactive_approvals))
    if strict_approved and (pending or invalid or set(approved) != set(allocations)):
        errors.append("strict mode requires every active source to be approved with matching evidence")

    status = "invalid" if errors or invalid else (
        "valid_pending_review" if pending or set(approved) != set(allocations) else "all_active_sources_approved"
    )
    return {
        "schema_version": "agi-corpus-source-review-audit-v1",
        "status": status,
        "source_registry_count": len(source_map),
        "active_source_count": len(allocations),
        "excluded_source_count": len(expected_excluded),
        "approved_source_count": len(approved) - len([item for item in invalid if item in approved]),
        "pending_source_ids": sorted(set(pending)),
        "invalid_source_ids": sorted(set(invalid)),
        "inactive_approval_ids": inactive_approvals,
        "review_queue": queue,
        "errors": errors,
        "strict_approved": strict_approved,
        "registry_git_blob_sha1": registry_blob_sha1,
        "mixture_git_blob_sha1": mixture_blob_sha1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--mixture", type=Path, default=MIXTURE)
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--approvals", type=Path, default=APPROVALS)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--strict-approved", action="store_true")
    args = parser.parse_args()

    result = validate_packet(
        read_json(args.registry),
        read_json(args.mixture),
        read_json(args.packet),
        read_json(args.approvals),
        registry_blob_sha1=git_blob_sha1(args.registry),
        mixture_blob_sha1=git_blob_sha1(args.mixture),
        strict_approved=args.strict_approved,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.report)
    print(rendered, end="")
    if result["status"] == "invalid" or (args.strict_approved and result["status"] != "all_active_sources_approved"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
