"""Summarize complete or partial Chinese/science source candidate pilot runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def summarize(raw_dir: Path, audit_path: Path | None, expected: tuple[str, ...]) -> dict[str, Any]:
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("expected shards must be unique and non-empty")
    paths = sorted(raw_dir.glob("*.jsonl")) if raw_dir.exists() else []
    by_stem = {p.stem: p for p in paths}
    present = [s for s in expected if s in by_stem]
    missing = [s for s in expected if s not in by_stem]
    unexpected = sorted(set(by_stem) - set(expected))
    sources = []
    total = 0
    empty = []
    for shard in present:
        path = by_stem[shard]
        meta_path = path.with_suffix(path.suffix + ".metadata.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"{shard}: missing metadata sidecar")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        required = ("dataset", "config", "revision", "records", "bytes", "output_sha256",
                    "filters", "declared_license", "license_review_status")
        absent = [k for k in required if k not in meta]
        if absent:
            raise ValueError(f"{shard}: missing metadata fields {absent}")
        components = {}
        count = 0
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError(f"{path}:{line_no}: expected JSON object")
                count += 1
                provenance = row.get("source_record_metadata")
                component = provenance.get("source") if isinstance(provenance, dict) else None
                if component:
                    components[component] = components.get(component, 0) + 1
        digest = _sha(path)
        if count != int(meta["records"]):
            raise ValueError(f"{shard}: JSONL count {count} != metadata records {meta['records']}")
        if path.stat().st_size != int(meta["bytes"]):
            raise ValueError(f"{shard}: file byte count disagrees with metadata")
        if digest != meta["output_sha256"]:
            raise ValueError(f"{shard}: SHA-256 disagrees with metadata")
        if count == 0 or path.stat().st_size == 0:
            empty.append(shard)
        total += count
        sources.append({
            "shard": shard, "file": path.name, "dataset": meta["dataset"],
            "config": meta["config"], "revision": meta["revision"],
            "records": count, "bytes": path.stat().st_size, "sha256": digest,
            "filters": meta["filters"], "declared_license": meta["declared_license"],
            "license_review_status": meta["license_review_status"],
            "component_source_counts": components,
        })
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path and audit_path.is_file() else None
    complete = not missing and not unexpected and not empty and len(present) == len(expected)
    return {
        "schema_version": "agi-100m-source-candidate-pilot-summary-v2",
        "status": "complete_candidate_sample_pending_human_rights_and_quality_review" if complete
                  else "partial_candidate_sample_incomplete_sources",
        "complete": complete,
        "expected_shards": list(expected), "expected_shard_count": len(expected),
        "present_shards": present, "present_shard_count": len(present),
        "missing_shards": missing, "empty_shards": empty, "unexpected_shards": unexpected,
        "candidate_sources": sources, "raw_documents": total,
        "deduplicated_population": audit.get("population_documents") if audit else None,
        "human_audit_sample_count": audit.get("sample_count") if audit else 0,
        "human_audit_report_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest()
            if audit_path and audit_path.is_file() else None,
        "limitations": [
            "Small pinned candidate sample only, not a complete dataset inventory.",
            "Declared dataset licenses do not establish rights for every underlying work.",
            "Source license review and human quality labels remain pending.",
            "No candidate records are approved for formal pretraining.",
        ],
    }

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--audit-report", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-shard", action="append", required=True)
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    result = summarize(a.raw_dir, a.audit_report, tuple(a.expected_shard))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "present_shard_count": result["present_shard_count"],
        "expected_shard_count": result["expected_shard_count"],
        "missing_shards": result["missing_shards"], "empty_shards": result["empty_shards"],
        "raw_documents": result["raw_documents"], "output": str(a.output),
    }, ensure_ascii=False), flush=True)
    if a.require_complete and not result["complete"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
