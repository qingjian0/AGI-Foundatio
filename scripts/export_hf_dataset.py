"""Export one pinned Hugging Face dataset source to normalized staging JSONL.

Install the optional dependency with: python -m pip install datasets
This script requires an explicit approval-manifest entry before any download.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

try:
    from scripts.domain_labels import classify_domain_from_metadata
    from scripts.validate_corpus_plan import APPROVALS, REGISTRY, load_json
except ModuleNotFoundError:
    from domain_labels import classify_domain_from_metadata
    from validate_corpus_plan import APPROVALS, REGISTRY, load_json


MULTILINGUAL_SELECTOR = "multilingual_non_zh_en"
EXCLUDED_LANGUAGE_CODES = frozenset({"cmn", "zho", "yue", "eng"})
MAPPING_METHOD = "human_reviewed_authoritative_mapping_v1"
MAPPING_REQUIRED_FIELDS = (
    "source_id", "record_id", "canonical_url", "domain_label",
    "taxonomy_authority", "taxonomy_value", "mapping_method",
    "reviewer_id", "reviewed_at", "mapping_version", "evidence_note",
    "decision",
)


def load_mapping_registry(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load accepted record mappings; rejected/deferred rows remain non-exportable."""
    mappings: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return mappings
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid mapping JSON at {path}:{line_number}: {error}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"mapping row at {path}:{line_number} must be an object")
            decision = row.get("decision")
            if decision not in {"accept", "reject", "defer"}:
                raise ValueError(
                    f"mapping decision at {path}:{line_number} must be accept/reject/defer"
                )
            if not row.get("source_id") or not row.get("record_id"):
                raise ValueError(
                    f"mapping row at {path}:{line_number} requires source_id and record_id"
                )
            if decision != "accept":
                continue
            missing = [field for field in MAPPING_REQUIRED_FIELDS if not row.get(field)]
            if missing:
                raise ValueError(
                    f"accepted mapping at {path}:{line_number} missing: {', '.join(missing)}"
                )
            if row["mapping_method"] != MAPPING_METHOD:
                raise ValueError(
                    f"accepted mapping at {path}:{line_number} has unsupported mapping_method"
                )
            if row["domain_label"] not in {"math_logic", "science_technology"}:
                raise ValueError(
                    f"accepted mapping at {path}:{line_number} has unsupported domain_label"
                )
            key = (str(row["source_id"]), str(row["record_id"]))
            if key in mappings:
                raise ValueError(
                    f"duplicate accepted mapping for source/record at {path}:{line_number}"
                )
            mappings[key] = row
    return mappings


def source_is_approved(source_id: str, approvals: dict[str, Any]) -> bool:
    return any(
        row.get("source_id") == source_id
        and row.get("decision") == "approved"
        and all(row.get(field) for field in (
            "approval_id", "reviewer", "reviewed_at", "license_basis", "permitted_use"
        ))
        for row in approvals.get("approved_sources", [])
        if isinstance(row, dict)
    )


def _nested(record: dict[str, Any], key: str) -> Any:
    metadata = record.get("metadata") or record.get("meta") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    return record.get(key) or metadata.get(key)


def normalize_export_record(
    record: dict[str, Any],
    source: dict[str, Any],
    *,
    mapping_registry: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    metadata = record.get("metadata") or record.get("meta") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    row = {
        "source_id": source["source_id"],
        "document_id": str(record.get("id") or record.get("document_id") or ""),
        "text": text,
        "license": _nested(record, "license") or source.get("dataset_license"),
        "url": _nested(record, "url"),
        "language": record.get("language") or _nested(record, "language"),
    }
    if metadata:
        row["source_metadata"] = metadata
    score = record.get("score")
    if score is None:
        score = metadata.get("score")
    if score is not None:
        row["score"] = score
    domain_label = record.get("domain_label") or _nested(record, "domain_label")
    if domain_label:
        row["domain_label"] = domain_label
        row["domain_label_method"] = "upstream_declared_v1"
        row["domain_label_confidence"] = 1.0
        row["domain_label_evidence"] = [{"field": "domain_label", "value": str(domain_label)}]
    elif source.get("required_domain_label"):
        taxonomy_metadata = dict(metadata)
        arxiv_metadata = record.get("arxiv_metadata")
        if isinstance(arxiv_metadata, dict):
            if arxiv_metadata.get("primary_category"):
                taxonomy_metadata["primary_category"] = arxiv_metadata["primary_category"]
            if arxiv_metadata.get("categories"):
                taxonomy_metadata["categories"] = arxiv_metadata["categories"]
        for field in (
            "primary_category", "arxiv_category", "categories", "category",
            "subjects", "subject", "mesh_terms", "discipline", "field",
        ):
            if field in record and field not in taxonomy_metadata:
                taxonomy_metadata[field] = record[field]
        inferred = classify_domain_from_metadata(taxonomy_metadata)
        if inferred:
            row.update(inferred)
            if isinstance(arxiv_metadata, dict):
                row["domain_label_provenance"] = record.get("arxiv_metadata_provenance", {
                    "provider": "arXiv Atom API",
                    "mapping_version": "arxiv-category-map-v1",
                })
    if not row.get("domain_label") and mapping_registry:
        mapping = mapping_registry.get((source["source_id"], row["document_id"]))
        if (
            mapping
            and mapping.get("canonical_url") == row.get("url")
            and mapping.get("domain_label") == source.get("required_domain_label")
        ):
            row["domain_label"] = mapping["domain_label"]
            row["domain_label_method"] = MAPPING_METHOD
            row["domain_label_confidence"] = 1.0
            row["domain_label_evidence"] = [{
                "field": "taxonomy_value",
                "value": mapping["taxonomy_value"],
            }]
            row["domain_label_provenance"] = {
                field: mapping[field]
                for field in (
                    "canonical_url", "taxonomy_authority", "taxonomy_value",
                    "mapping_method", "reviewer_id", "reviewed_at",
                    "mapping_version", "evidence_note", "record_id",
                )
            }
    if source.get("record_license_required") and not _nested(record, "license"):
        row["license"] = None
    return row


def resolve_multilingual_configs(config_names: Iterable[str]) -> list[str]:
    """Select non-Chinese/non-Cantonese/non-English configs by exact language code."""
    selected = []
    for name in config_names:
        language_code = name.lower().split("_", 1)[0].split("-", 1)[0]
        if language_code not in EXCLUDED_LANGUAGE_CODES:
            selected.append(name)
    return sorted(selected)


def get_resolved_multilingual_configs(dataset_id: str, revision: str) -> list[str]:
    try:
        from datasets import get_dataset_config_names
    except ImportError as error:
        raise RuntimeError(
            "Hugging Face export requires the optional 'datasets' package"
        ) from error
    names = get_dataset_config_names(dataset_id, revision=revision)
    selected = resolve_multilingual_configs(names)
    if not selected:
        raise RuntimeError("multilingual selector resolved to zero configs")
    return selected


def iter_dataset_records(
    dataset_id: str,
    revision: str,
    config: str | None,
    split: str,
    *,
    resolved_configs: list[str] | None = None,
) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Hugging Face export requires the optional 'datasets' package"
        ) from error

    if config == MULTILINGUAL_SELECTOR:
        selected = resolved_configs or get_resolved_multilingual_configs(dataset_id, revision)
        if not selected:
            raise RuntimeError("multilingual selector resolved to zero configs")
        for name in selected:
            dataset = load_dataset(
                dataset_id, name, split=split, streaming=True, revision=revision
            )
            for record in dataset:
                yield dict(record)
        return

    kwargs: dict[str, Any] = {
        "path": dataset_id,
        "split": split,
        "streaming": True,
        "revision": revision,
    }
    if config and config != "default":
        kwargs["name"] = config
    dataset = load_dataset(**kwargs)
    for record in dataset:
        yield dict(record)


def export_source(
    source: dict[str, Any],
    output_path: Path,
    *,
    approvals: dict[str, Any],
    max_records: int = 0,
    expected_language: str | None = None,
    min_language_score: float = 0.0,
    mapping_registry: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    source_id = source["source_id"]
    if max_records < 0 or min_language_score < 0:
        raise ValueError("max_records and min_language_score must be non-negative")
    if not source_is_approved(source_id, approvals):
        raise PermissionError(f"source {source_id} has no complete approved entry")
    revision = source.get("revision")
    if not isinstance(revision, str) or len(revision) != 40:
        raise ValueError(f"source {source_id} has no pinned 40-character revision")
    if source.get("access_status") != "public":
        raise PermissionError(f"source {source_id} access status is not public")

    resolved_configs = None
    if source.get("config") == MULTILINGUAL_SELECTOR:
        resolved_configs = get_resolved_multilingual_configs(source["dataset_id"], revision)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    count = 0
    text_bytes = 0
    skipped = 0
    try:
        with output_path.open("w", encoding="utf-8") as output:
            for raw in iter_dataset_records(
                source["dataset_id"],
                revision,
                source.get("config"),
                source.get("split", "train"),
                resolved_configs=resolved_configs,
            ):
                if expected_language and raw.get("language") != expected_language:
                    skipped += 1
                    continue
                language_score = raw.get("language_score")
                if language_score is not None and float(language_score) < min_language_score:
                    skipped += 1
                    continue
                normalized = normalize_export_record(
                    raw, source, mapping_registry=mapping_registry
                )
                if normalized is None:
                    skipped += 1
                    continue
                encoded = normalized["text"].encode("utf-8")
                output.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                count += 1
                text_bytes += len(encoded)
                if max_records and count >= max_records:
                    break
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    result = {
        "source_id": source_id,
        "dataset_id": source["dataset_id"],
        "revision": revision,
        "config_selector": source.get("config"),
        "resolved_configs": resolved_configs,
        "split": source.get("split", "train"),
        "exported_records": count,
        "exported_text_bytes": text_bytes,
        "skipped_records": skipped,
        "staging_path": output_path.name,
        "approval_required": True,
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result["manifest_path"] = manifest_path.name
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--expected-language", default=None)
    parser.add_argument("--min-language-score", type=float, default=0.0)
    parser.add_argument(
        "--mapping-registry",
        type=Path,
        default=None,
        help="optional JSONL registry of human-reviewed authoritative domain mappings",
    )
    args = parser.parse_args()
    registry = load_json(REGISTRY)
    approvals = load_json(APPROVALS)
    source = next(
        (row for row in registry["sources"] if row["source_id"] == args.source_id),
        None,
    )
    if source is None:
        raise SystemExit(f"unknown source_id: {args.source_id}")
    output_path = args.output_dir / f"{args.source_id}.jsonl"
    result = export_source(
        source,
        output_path,
        approvals=approvals,
        max_records=args.max_records,
        expected_language=args.expected_language,
        min_language_score=args.min_language_score,
        mapping_registry=(
            load_mapping_registry(args.mapping_registry)
            if args.mapping_registry else None
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
