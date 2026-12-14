"""Summarize complete or partial Chinese/science source candidate pilot runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(
    raw_dir: Path,
    audit_path: Path | None,
    expected: tuple[str, ...],
) -> dict[str, Any]:
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("expected shards must be unique and non-empty")

    paths = sorted(raw_dir.glob("*.jsonl")) if raw_dir.exists() else []
    by_stem = {path.stem: path for path in paths}
    present = [shard for shard in expected if shard in by_stem]
    missing = [shard for shard in expected if shard not in by_stem]
    unexpected = sorted(set(by_stem) - set(expected))

    sources: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    empty: list[str] = []
    total_records = 0

    for shard in present:
        path = by_stem[shard]
        metadata_path = path.with_suffix(path.suffix + ".metadata.json")
        try:
            if not metadata_path.is_file():
                raise FileNotFoundError("metadata sidecar is missing")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            required = (
                "dataset", "config", "revision", "records", "bytes",
                "output_sha256", "filters", "declared_license",
                "license_review_status",
            )
            absent = [key for key in required if key not in metadata]
            if absent:
                raise ValueError(f"metadata fields missing: {absent}")

            component_counts: dict[str, int] = {}
            actual_records = 0
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise TypeError(f"line {line_number} is not a JSON object")
                    actual_records += 1
                    provenance = row.get("source_record_metadata")
                    component = provenance.get("source") if isinstance(provenance, dict) else None
                    if component:
                        component_counts[component] = component_counts.get(component, 0) + 1

            actual_bytes = path.stat().st_size
            actual_sha = _sha(path)
            if actual_records != int(metadata["records"]):
                raise ValueError(
                    f"JSONL records {actual_records} != metadata records {metadata['records']}"
                )
            if actual_bytes != int(metadata["bytes"]):
                raise ValueError(
                    f"file bytes {actual_bytes} != metadata bytes {metadata['bytes']}"
                )
            if actual_sha != metadata["output_sha256"]:
                raise ValueError("SHA-256 differs from metadata output_sha256")
            if actual_records == 0 or actual_bytes == 0:
                empty.append(shard)

            total_records += actual_records
            sources.append({
                "shard": shard,
                "file": path.name,
                "dataset": metadata["dataset"],
                "config": metadata["config"],
                "revision": metadata["revision"],
                "records": actual_records,
                "bytes": actual_bytes,
                "sha256": actual_sha,
                "filters": metadata["filters"],
                "declared_license": metadata["declared_license"],
                "license_review_status": metadata["license_review_status"],
                "component_source_counts": component_counts,
            })
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
            invalid.append({
                "shard": shard,
                "file": path.name,
                "error_type": type(error).__name__,
                "error": str(error),
            })

    audit = None
    audit_report_status = "not_generated"
    audit_report_error = None
    if audit_path is not None and audit_path.is_file():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit_report_status = "valid"
        except (OSError, json.JSONDecodeError, TypeError) as error:
            # Human-sample/report status is tracked separately from source-shard
            # completeness. A broken optional audit report must not invalidate
            # otherwise complete, hash-verified source shards.
            audit_report_status = "invalid"
            audit_report_error = f"{type(error).__name__}: {error}"

    complete = (
        not missing
        and not unexpected
        and not empty
        and not invalid
        and len(sources) == len(expected)
    )
    return {
        "schema_version": "agi-100m-source-candidate-pilot-summary-v2",
        "status": (
            "complete_candidate_sample_pending_human_rights_and_quality_review"
            if complete else "partial_candidate_sample_incomplete_sources"
        ),
        "complete": complete,
        "expected_shards": list(expected),
        "expected_shard_count": len(expected),
        "present_shards": present,
        "present_shard_count": len(present),
        "validated_shards": [row["shard"] for row in sources],
        "validated_shard_count": len(sources),
        "missing_shards": missing,
        "empty_shards": empty,
        "invalid_shards": invalid,
        "unexpected_shards": unexpected,
        "candidate_sources": sources,
        "raw_documents": total_records,
        "deduplicated_population": audit.get("population_documents") if audit else None,
        "human_audit_sample_count": audit.get("sample_count") if audit else 0,
        "human_audit_report_status": audit_report_status,
        "human_audit_report_error": audit_report_error,
        "human_audit_report_sha256": (
            hashlib.sha256(audit_path.read_bytes()).hexdigest()
            if audit_path is not None and audit_path.is_file() and audit is not None
            else None
        ),
        "limitations": [
            "A small pinned candidate sample is not a complete dataset inventory.",
            "Declared dataset licenses do not establish rights for every underlying work.",
            "All source license_review_status values require review.",
            "Human labels are blank until a reviewer annotates the audit JSONL.",
            "No candidate records are approved for formal pretraining by this report.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-shard", action="append", required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    result = summarize(args.raw_dir, args.audit_report, tuple(args.expected_shard))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "present_shard_count": result["present_shard_count"],
        "validated_shard_count": result["validated_shard_count"],
        "expected_shard_count": result["expected_shard_count"],
        "missing_shards": result["missing_shards"],
        "invalid_shards": result["invalid_shards"],
        "raw_documents": result["raw_documents"],
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    if args.require_complete and not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
