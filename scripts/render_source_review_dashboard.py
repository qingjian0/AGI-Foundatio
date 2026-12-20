"""Render a read-only human review dashboard for AGI-100M corpus sources."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECISIONS = ROOT / "corpus/source-review-decisions-v1.json"
DEFAULT_REGISTRY = ROOT / "corpus/source-registry-v1.json"
DEFAULT_APPROVALS = ROOT / "corpus/approvals-v1.json"

REQUIRED_REVIEW_FIELDS = (
    "approval_id",
    "reviewer",
    "reviewed_at",
    "source_card_url",
    "license_terms_url",
    "license_basis",
    "permitted_use",
    "decision_rationale",
    "evidence_snapshot_uri",
    "evidence_snapshot_sha256",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _cell(value: object) -> str:
    return str(value if value not in (None, "") else "—").replace("|", "\\|").replace("\n", " ")


def _missing_review_fields(source: dict[str, Any]) -> list[str]:
    review = source.get("review")
    if not isinstance(review, dict):
        return list(REQUIRED_REVIEW_FIELDS) + (
            ["record_license_basis"] if source.get("record_license_required") else []
        )
    required = list(REQUIRED_REVIEW_FIELDS)
    if source.get("record_license_required"):
        required.append("record_license_basis")
    return [key for key in required if not str(review.get(key, "")).strip()]


def build_dashboard(
    decisions: dict[str, Any],
    registry: dict[str, Any],
    approvals: dict[str, Any],
    *,
    as_of: str = "not recorded",
) -> tuple[str, dict[str, Any]]:
    """Build deterministic Markdown without mutating or approving any source."""
    active = decisions.get("active_sources")
    excluded = decisions.get("excluded_sources", [])
    registry_rows = registry.get("sources")
    approved_rows = approvals.get("approved_sources", [])
    if not isinstance(active, list) or not isinstance(excluded, list):
        raise TypeError("source decision packet requires active_sources and excluded_sources lists")
    if not isinstance(registry_rows, list) or not isinstance(approved_rows, list):
        raise TypeError("source registry and approval manifest require source lists")

    active_ids = [row.get("source_id") for row in active if isinstance(row, dict)]
    if len(active_ids) != len(active) or len(set(active_ids)) != len(active_ids):
        raise ValueError("active source rows must be objects with unique source_id values")
    registry_by_id = {
        row["source_id"]: row for row in registry_rows
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    }
    approvals_by_id = {
        row["source_id"]: row for row in approved_rows
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    }
    errors: list[str] = []
    for source in active:
        source_id = source["source_id"]
        registered = registry_by_id.get(source_id)
        if registered is None:
            errors.append(f"{source_id}: missing from current source registry")
            continue
        for key in ("dataset_id", "revision", "config", "split", "category"):
            if source.get(key) != registered.get(key):
                errors.append(f"{source_id}: {key} differs from source registry")
        decision = source.get("decision")
        if decision not in {"pending", "approved", "rejected", "deferred"}:
            errors.append(f"{source_id}: unknown decision {decision!r}")
        approval = approvals_by_id.get(source_id)
        if decision == "approved" and approval is None:
            errors.append(f"{source_id}: approved decision lacks approvals-v1.json record")
        if decision != "approved" and approval is not None:
            errors.append(f"{source_id}: approval record exists while decision is {decision}")
        if approval is not None:
            review = source.get("review", {})
            if approval.get("approval_id") != review.get("approval_id"):
                errors.append(f"{source_id}: approval_id differs between decision and approval manifest")

    decisions_count = Counter(str(row.get("decision", "unknown")) for row in active)
    category_bytes: dict[str, int] = defaultdict(int)
    missing_by_source: dict[str, list[str]] = {}
    for source in active:
        category_bytes[str(source.get("category", "unknown"))] += int(source.get("target_bytes", 0))
        missing = _missing_review_fields(source)
        if missing:
            missing_by_source[str(source["source_id"])] = missing
    total_bytes = sum(category_bytes.values())
    fully_approved = (
        len(active) > 0
        and decisions_count.get("approved", 0) == len(active)
        and len(approved_rows) == len(active)
        and not errors
    )

    lines = [
        "# AGI-100M corpus source review dashboard",
        "",
        f"**Dashboard date:** {as_of}  ",
        "**Mode:** read-only review aid; this report does not approve, reject, or release any source.",
        "",
        "## Current gate",
        "",
        f"- Active sources: **{len(active)}**",
        f"- Approved: **{decisions_count.get('approved', 0)}**",
        f"- Pending: **{decisions_count.get('pending', 0)}**",
        f"- Rejected: **{decisions_count.get('rejected', 0)}**",
        f"- Deferred: **{decisions_count.get('deferred', 0)}**",
        f"- Excluded reserve/quarantine entries: **{len(excluded)}**",
        f"- Approved-source manifest entries: **{len(approved_rows)}**",
        f"- Total active byte quota: **{total_bytes:,} bytes**",
        f"- Registry/approval consistency errors: **{len(errors)}**",
        f"- Release gate: **{'READY FOR STRICT VALIDATION' if fully_approved else 'BLOCKED — HUMAN REVIEW / CONSISTENCY WORK REMAINS'}**",
        "",
        "The source-review validator and production trainer remain authoritative. This dashboard only summarizes their input records.",
        "",
        "## Quota by category",
        "",
        "| Category | Target bytes | Share |",
        "|---|---:|---:|",
    ]
    for category, amount in sorted(category_bytes.items()):
        share = amount / total_bytes * 100 if total_bytes else 0.0
        lines.append(f"| {_cell(category)} | {amount:,} | {share:.2f}% |")
    lines.extend(["", "## Active source register", "",
        "| Source ID | Category | Target bytes | Decision | License status | Record license | Required domain |",
        "|---|---|---:|---|---|---|---|"])
    for source in sorted(active, key=lambda row: (str(row.get("category")), str(row.get("source_id")))):
        lines.append("| " + " | ".join((
            _cell(source.get("source_id")),
            _cell(source.get("category")),
            f"{int(source.get('target_bytes', 0)):,}",
            _cell(source.get("decision")),
            _cell(source.get("license_status")),
            "required" if source.get("record_license_required") else "not flagged",
            _cell(source.get("required_domain_label")),
        )) + " |")

    lines.extend(["", "## Source-by-source review work", ""])
    for source in sorted(active, key=lambda row: str(row.get("source_id"))):
        source_id = str(source["source_id"])
        review = source.get("review", {}) if isinstance(source.get("review"), dict) else {}
        missing = missing_by_source.get(source_id, [])
        lines.extend([
            f"### {source_id}",
            "",
            f"- Dataset: `{_cell(source.get('dataset_id'))}`",
            f"- Revision/config/split: `{_cell(source.get('revision'))}` / `{_cell(source.get('config'))}` / `{_cell(source.get('split'))}`",
            f"- Category/quota: `{_cell(source.get('category'))}` / `{int(source.get('target_bytes', 0)):,} UTF-8 bytes`",
            f"- Current decision: **{_cell(source.get('decision'))}**",
            f"- Dataset-license metadata (evidence only): `{_cell(source.get('dataset_license'))}`",
            f"- Record-level license required: **{bool(source.get('record_license_required'))}**",
            f"- Allowed record licenses: `{_cell(', '.join(source.get('allowed_record_licenses', [])))}`",
            f"- Required record fields: `{_cell(', '.join(source.get('required_fields', [])))}`",
            f"- Required domain label: `{_cell(source.get('required_domain_label'))}`",
            f"- Upstream dataset card: {_cell(review.get('source_card_url'))}",
            f"- License/terms reference: {_cell(review.get('license_terms_url'))}",
            f"- Evidence snapshot: {_cell(review.get('evidence_snapshot_uri'))}",
            f"- Evidence SHA-256: `{_cell(review.get('evidence_snapshot_sha256'))}`",
            f"- Existing evidence note (not a decision): {_cell(review.get('license_basis'))}",
            f"- Existing permitted-use note (not an approval): {_cell(review.get('permitted_use'))}",
            f"- Missing human-review fields: `{_cell(', '.join(missing))}`",
            "",
            "Reviewer checklist:",
            "- [ ] Inspect the pinned upstream dataset card and exact license/terms clause.",
            "- [ ] Verify source provenance and whether the license covers the underlying content, not only the dataset database.",
            "- [ ] For record-level sources, verify filtering, license normalization, URL provenance, and rejected-record handling.",
            "- [ ] Record reviewer, date, unique approval ID, permitted use, obligations, exclusions and rationale.",
            "- [ ] Update both the decision row and approvals-v1.json consistently; rerun the strict validator.",
            "",
        ])

    lines.extend(["## Excluded reserve / quarantine", ""])
    if not excluded:
        lines.append("No excluded reserve/quarantine rows.")
    else:
        lines.extend(["| Source ID | Status | License status | Reason |", "|---|---|---|---|"])
        for row in sorted(excluded, key=lambda item: str(item.get("source_id"))):
            lines.append("| " + " | ".join((
                _cell(row.get("source_id")),
                _cell(row.get("ingest_status")),
                _cell(row.get("license_status")),
                _cell(row.get("reason")),
            )) + " |")
    if errors:
        lines.extend(["", "## Consistency errors", ""] + [f"- {error}" for error in errors])
    lines.extend(["", "## Source approval boundary", "",
        "A public repository, dataset license tag, prefilled evidence note, or successful dashboard render is not an approval. Only complete reviewer decisions and matching records in `corpus/approvals-v1.json`, accepted by `scripts/validate_source_review_decisions.py --strict-approved`, can advance the corpus release gate.",
        "",
    ])
    summary = {
        "active_sources": len(active),
        "excluded_sources": len(excluded),
        "approved": decisions_count.get("approved", 0),
        "pending": decisions_count.get("pending", 0),
        "rejected": decisions_count.get("rejected", 0),
        "deferred": decisions_count.get("deferred", 0),
        "approved_manifest_entries": len(approved_rows),
        "target_bytes": total_bytes,
        "category_bytes": dict(sorted(category_bytes.items())),
        "missing_review_fields_by_source": missing_by_source,
        "consistency_errors": errors,
        "release_ready": fully_approved,
    }
    return "\n".join(lines), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--approvals", type=Path, default=DEFAULT_APPROVALS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of", default="not recorded")
    args = parser.parse_args()
    markdown, summary = build_dashboard(
        _read_json(args.decisions), _read_json(args.registry), _read_json(args.approvals),
        as_of=args.as_of,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(markdown, encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
