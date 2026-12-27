"""Create a reproducible, provenance-aware audit sample from acquired mixture shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stratum(row: dict[str, Any]) -> tuple[str, str, str]:
    source = row.get("source") if isinstance(row.get("source"), dict) else {}
    return (
        str(row.get("primary_category") or "missing-category"),
        str(source.get("source_id") or "missing-source"),
        str(source.get("config") or "default-config"),
    )


def stratified_sample(
    paths: list[Path], per_stratum: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int]:
    """Reservoir-sample each category × dataset × config stratum."""
    if per_stratum < 1:
        raise ValueError("per-stratum sample size must be positive")
    reservoirs: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    populations: dict[tuple[str, str, str], int] = defaultdict(int)
    rngs: dict[tuple[str, str, str], random.Random] = {}
    total = 0

    for path in sorted(paths, key=lambda item: str(item)):
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{path}:{line_number} must be an object with string text")
                source = row.get("source") if isinstance(row.get("source"), dict) else {}
                key = _stratum(row)
                populations[key] += 1
                total += 1
                if key not in rngs:
                    rngs[key] = random.Random(f"{seed}:{'|'.join(key)}")
                sample = {
                    "text": row["text"],
                    "document_id": row.get("document_id"),
                    "content_sha256": row.get("content_sha256"),
                    "document_url": row.get("document_url"),
                    "title": row.get("title"),
                    "primary_category": row.get("primary_category"),
                    "source": source,
                    "input_file": str(path),
                    "audit_stratum": "|".join(key),
                    "audited_category": None,
                    "audited_source_relevance": None,
                    "audited_language": None,
                    "audited_quality": None,
                    "audit_notes": "",
                }
                reservoir = reservoirs[key]
                seen = populations[key]
                if len(reservoir) < per_stratum:
                    reservoir.append(sample)
                else:
                    replacement = rngs[key].randrange(seen)
                    if replacement < per_stratum:
                        reservoir[replacement] = sample

    selected: list[dict[str, Any]] = []
    report: dict[str, dict[str, Any]] = {}
    for key in sorted(populations):
        rows = sorted(
            reservoirs[key],
            key=lambda item: (
                str(item.get("content_sha256") or ""),
                str(item.get("document_id") or ""),
                item["input_file"],
            ),
        )
        population = populations[key]
        sampled = len(rows)
        weight = population / sampled
        label = "|".join(key)
        for row in rows:
            row["audit_stratum_population"] = population
            row["audit_stratum_sampled"] = sampled
            row["audit_sampling_weight"] = weight
        report[label] = {
            "primary_category": key[0],
            "source_id": key[1],
            "config": key[2],
            "population": population,
            "sampled": sampled,
            "sampling_weight": weight,
        }
        selected.extend(rows)
    return selected, report, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files not found: {missing}")

    selected, strata, population = stratified_sample(args.input, args.per_stratum, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    source_statuses: dict[str, set[str]] = defaultdict(set)
    missing_source_fields = defaultdict(int)
    for row in selected:
        source = row.get("source") or {}
        source_id = str(source.get("source_id") or "missing-source")
        source_statuses[source_id].add(str(source.get("license_review_status") or "missing"))
        for field in ("source_id", "dataset_revision", "source_url", "declared_license"):
            if not source.get(field):
                missing_source_fields[field] += 1

    report = {
        "schema_version": "agi-100m-acquired-mixture-human-audit-v1",
        "status": "sample_manifest_only_pending_human_review",
        "method": "deterministic-reservoir-sampling-by-category-source-config",
        "seed": args.seed,
        "per_stratum_cap": args.per_stratum,
        "population_documents": population,
        "sample_count": len(selected),
        "input_files": {
            str(path): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in sorted(args.input, key=lambda item: str(item))
        },
        "strata": strata,
        "source_license_review_statuses": {
            source_id: sorted(statuses) for source_id, statuses in sorted(source_statuses.items())
        },
        "sample_missing_source_fields": dict(sorted(missing_source_fields.items())),
        "annotation_fields": [
            "audited_category", "audited_source_relevance", "audited_language",
            "audited_quality", "audit_notes"
        ],
        "weighting": "population/sample expansion weight within each category×source×config stratum",
        "limitations": [
            "Sampling does not verify source licenses or underlying content rights.",
            "Human labels are required before classifier metrics or release decisions.",
            "This manifest is not training approval and does not modify source shards."
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "population_documents": population,
        "sample_count": len(selected), "strata": len(strata),
        "report": str(args.report)
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
