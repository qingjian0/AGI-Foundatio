"""Validate corpus source registry metadata before corpus ingestion.

This checks metadata shape and traceability fields; it does not determine whether
a license grants the intended rights. The release gate performs the stricter
verified-status check after human review.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import urllib.parse


REQUIRED_FIELDS = ("source_id", "source_url", "license", "license_url", "collected_at")
ALLOWED_REVIEW_STATUSES = {"pending", "verified", "rejected", "unverified"}


def is_http_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_entry(key: str, entry: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(entry, dict):
        return [f"{key}: entry must be a JSON object"]
    for field in REQUIRED_FIELDS:
        value = entry.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key}: missing required field {field}")
    for field in ("source_url", "license_url", "terms_url"):
        value = entry.get(field)
        if value is not None and value != "" and not is_http_url(value):
            errors.append(f"{key}: {field} must be an absolute http(s) URL")
    collected_at = entry.get("collected_at")
    if isinstance(collected_at, str) and collected_at.strip():
        try:
            datetime.date.fromisoformat(collected_at)
        except ValueError:
            errors.append(f"{key}: collected_at must use YYYY-MM-DD")
    status = entry.get("license_review_status", "unverified")
    if not isinstance(status, str) or status not in ALLOWED_REVIEW_STATUSES:
        errors.append(f"{key}: license_review_status must be one of {sorted(ALLOWED_REVIEW_STATUSES)}")
    reviewer = entry.get("reviewed_by")
    if status == "verified" and (not isinstance(reviewer, str) or not reviewer.strip()):
        errors.append(f"{key}: reviewed_by is required when license_review_status is verified")
    return errors


def validate_registry(data: object, input_paths: list[str] | None = None) -> list[str]:
    if not isinstance(data, dict) or not data:
        return ["source registry must be a non-empty JSON object keyed by input path, basename, or '*'"]
    errors: list[str] = []
    for key, entry in data.items():
        if not isinstance(key, str) or not key.strip():
            errors.append("registry keys must be non-empty strings")
            continue
        errors.extend(validate_entry(key, entry))
    if input_paths:
        for path in input_paths:
            if path not in data and pathlib.Path(path).name not in data and "*" not in data:
                errors.append(f"{path}: no matching registry entry (full path, basename, or '*')")
    ids = [
        entry.get("source_id")
        for entry in data.values()
        if isinstance(entry, dict) and isinstance(entry.get("source_id"), str)
    ]
    if len(ids) != len(set(ids)):
        errors.append("source_id values must be unique within the registry")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=pathlib.Path, required=True)
    parser.add_argument("--input", type=pathlib.Path, nargs="*", default=[])
    parser.add_argument("--report", type=pathlib.Path, default=None)
    args = parser.parse_args()
    try:
        data = json.loads(args.metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors = [f"cannot read registry JSON: {exc}"]
    else:
        errors = validate_registry(data, [str(path) for path in args.input])
    report = {"valid": not errors, "entries": len(data) if "data" in locals() and isinstance(data, dict) else 0,
              "errors": errors,
              "note": "Structural validation only; it does not independently establish license permissions."}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
