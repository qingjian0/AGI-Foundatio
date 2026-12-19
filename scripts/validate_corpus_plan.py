"""Validate the pinned AGI corpus source registry, byte mixture and approvals."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "corpus/source-registry-v1.json"
MIXTURE = ROOT / "corpus/mixture-v1.json"
APPROVALS = ROOT / "corpus/approvals-v1.json"
REPORT = ROOT / "reports/corpus-plan-audit-v1.json"
SHA40 = re.compile(r"^[0-9a-f]{40}$")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def validate_plan(
    registry: dict[str, Any],
    mixture: dict[str, Any],
    approvals: dict[str, Any],
    *,
    strict_approved: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    sources = registry.get("sources", [])
    source_map = {row.get("source_id"): row for row in sources if row.get("source_id")}
    if len(source_map) != len(sources):
        errors.append("source_id values must be unique and non-empty")

    categories = mixture.get("categories", [])
    if not categories:
        errors.append("mixture must contain categories")
    seen_categories: set[str] = set()
    seen_allocations: set[str] = set()
    category_results: list[dict[str, Any]] = []
    category_sum = 0
    share_sum = 0.0
    target_total = int(mixture.get("target_units", 0))
    if mixture.get("unit") != "utf8_bytes_equal_to_byte_tokenizer_tokens":
        errors.append("mixture unit must match the byte-tokenizer training protocol")

    approved_rows = approvals.get("approved_sources", [])
    approved_map = {
        row.get("source_id"): row
        for row in approved_rows
        if isinstance(row, dict) and row.get("source_id")
    }
    if len(approved_map) != len(approved_rows):
        errors.append("approval source_id values must be unique and non-empty")

    source_counts = Counter(
        row["source_id"] for row in approved_rows
        if isinstance(row, dict) and row.get("source_id")
    )
    approval_ids = Counter(
        row["approval_id"].strip() for row in approved_map.values()
        if isinstance(row.get("approval_id"), str)
    )
    pending_approvals: list[str] = []
    invalid_approvals: list[str] = []
    review_queue: list[dict[str, Any]] = []
    used_sources: list[str] = []

    for category in categories:
        name = category.get("category")
        if not name or name in seen_categories:
            errors.append(f"category missing or duplicated: {name!r}")
            continue
        seen_categories.add(name)
        expected_bytes = int(category.get("target_bytes", 0))
        expected_share = float(category.get("share_pct", 0))
        allocation_sum = 0
        for allocation in category.get("allocations", []):
            source_id = allocation.get("source_id")
            quota = int(allocation.get("target_bytes", 0))
            if not source_id or source_id in seen_allocations:
                errors.append(f"source allocation missing or duplicated: {source_id!r}")
                continue
            seen_allocations.add(source_id)
            source = source_map.get(source_id)
            if source is None:
                errors.append(f"mixture references unknown source: {source_id}")
                continue
            used_sources.append(source_id)
            allocation_sum += quota
            if quota <= 0:
                errors.append(f"source quota must be positive: {source_id}")
            if source.get("category") != name:
                errors.append(
                    f"source category mismatch for {source_id}: "
                    f"registry={source.get('category')}, mixture={name}"
                )
            revision = source.get("revision")
            if not isinstance(revision, str) or not SHA40.fullmatch(revision):
                errors.append(f"used source must have a pinned 40-char revision: {source_id}")
            if source.get("access_status") != "public":
                errors.append(
                    f"used source is not publicly accessible: "
                    f"{source_id} ({source.get('access_status')})"
                )
            if source_id not in approved_map:
                review_status = "missing"
                pending_approvals.append(source_id)
            else:
                approval = approved_map[source_id]
                required_fields = (
                    "approval_id", "reviewer", "reviewed_at",
                    "license_basis", "permitted_use",
                )
                missing = [
                    field for field in required_fields
                    if not isinstance(approval.get(field), str) or not approval[field].strip()
                ]
                duplicate = (
                    "approval_id" not in missing
                    and approval_ids[approval["approval_id"].strip()] > 1
                )
                if duplicate:
                    errors.append(f"approval_id must be unique for {source_id}")
                if missing:
                    errors.append(
                        f"approval for {source_id} missing fields: {', '.join(missing)}"
                    )
                if approval.get("decision") != "approved":
                    errors.append(f"approval decision for {source_id} is not approved")
                if (
                    missing or duplicate or source_counts[source_id] != 1
                    or approval.get("decision") != "approved"
                ):
                    invalid_approvals.append(source_id)
                    review_status = "invalid"
                else:
                    review_status = "approved"
            if review_status != "approved":
                review_queue.append({
                    "source_id": source_id,
                    "dataset_id": source.get("dataset_id"),
                    "revision": revision,
                    "category": name,
                    "target_bytes": quota,
                    "license_status": source.get("license_status"),
                    "approval_status": review_status,
                })
        if allocation_sum != expected_bytes:
            errors.append(
                f"{name} allocation bytes {allocation_sum} != category target {expected_bytes}"
            )
        category_sum += expected_bytes
        share_sum += expected_share
        if target_total and expected_bytes != round(target_total * expected_share / 100):
            errors.append(
                f"{name} target bytes do not match declared share {expected_share}%"
            )
        category_results.append({
            "category": name,
            "share_pct": expected_share,
            "target_bytes": expected_bytes,
            "allocation_bytes": allocation_sum,
            "allocation_count": len(category.get("allocations", [])),
        })

    if category_sum != target_total:
        errors.append(f"category total {category_sum} != target_units {target_total}")
    if abs(share_sum - 100.0) > 1e-9:
        errors.append(f"category shares sum to {share_sum}, expected 100")
    inactive = sorted(set(approved_map) - seen_allocations)
    if strict_approved and inactive:
        errors.append("approvals for inactive sources: " + ", ".join(inactive))
    if strict_approved and pending_approvals:
        errors.append(
            "source approval missing for: " + ", ".join(sorted(pending_approvals))
        )

    return {
        "report_version": "corpus-plan-audit-v1",
        "target_units": target_total,
        "unit": mixture.get("unit"),
        "source_registry_count": len(sources),
        "used_source_count": len(used_sources),
        "approved_source_count": len(used_sources) - len(review_queue),
        "invalid_source_approvals": sorted(invalid_approvals),
        "inactive_source_approvals": inactive,
        "review_queue": sorted(review_queue, key=lambda row: -row["target_bytes"]),
        "pending_source_approval_count": len(pending_approvals),
        "pending_source_approvals": sorted(pending_approvals),
        "categories": category_results,
        "category_share_sum_pct": share_sum,
        "category_byte_sum": category_sum,
        "strict_approved": strict_approved,
        "errors": errors,
        "status": "failed" if errors else (
            "valid_plan_pending_human_approvals" if pending_approvals else "valid_and_approved"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--mixture", type=Path, default=MIXTURE)
    parser.add_argument("--approvals", type=Path, default=APPROVALS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--strict-approved", action="store_true")
    args = parser.parse_args()

    result = validate_plan(
        load_json(args.registry),
        load_json(args.mixture),
        load_json(args.approvals),
        strict_approved=args.strict_approved,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "target_units": result["target_units"],
        "used_source_count": result["used_source_count"],
        "approved_source_count": result["approved_source_count"],
        "pending_source_approval_count": result["pending_source_approval_count"],
        "status": result["status"],
        "report": str(args.report),
        "errors": result["errors"],
    }, ensure_ascii=False, indent=2))
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
