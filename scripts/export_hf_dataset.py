"""Export one pinned Hugging Face dataset source to normalized staging JSONL.

Install the optional dependency with: python -m pip install datasets
This script requires an explicit approval-manifest entry before any download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

try:
    from scripts.corpus_provenance import parse_json_document, read_json_document
    from scripts.domain_labels import classify_domain_from_metadata
    from scripts.validate_corpus_plan import APPROVALS, REGISTRY, load_json
except ModuleNotFoundError:
    from corpus_provenance import parse_json_document, read_json_document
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
                raise TypeError(f"mapping row at {path}:{line_number} must be an object")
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


def source_is_approved(
    source_id: str, approvals: dict[str, Any], *, source: dict[str, Any] | None = None,
) -> bool:
    rows = [
        row for row in approvals.get("approved_sources", [])
        if isinstance(row, dict) and row.get("source_id") == source_id
    ]
    if len(rows) != 1:
        return False
    row = rows[0]
    if row.get("decision") != "approved" or not all(row.get(field) for field in (
        "approval_id", "reviewer", "reviewed_at", "license_basis", "permitted_use"
    )):
        return False
    if source is not None:
        # Match the binding required by the strict source-review validator.
        # An approval for an old revision/config/split cannot authorize a new download.
        if any(row.get(field) != source.get(field) for field in ("dataset_id", "revision", "config", "split")):
            return False
        if source.get("record_license_required") and not row.get("record_license_basis"):
            return False
    return True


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
    # Preserve selected top-level upstream fields verbatim, including zero values.
    # These are claims from the upstream row, not interpreted license evidence.
    upstream_fields = (
        "language_script", "language_score", "dump", "date", "file_path",
        "minhash_cluster_size", "top_langs", "wordlist_ratio",
    )
    upstream = {key: record[key] for key in upstream_fields if key in record}
    if upstream:
        row["upstream_metadata"] = upstream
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
    seen = set()
    for name in config_names:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("invalid or duplicate upstream config")
        seen.add(name)
        if name.endswith("_removed"):
            continue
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


CONFIG_PLAN_SCHEMA = "agi-hf-config-plan-v1"
PINNED_FINEWEB2_INVENTORY = (
    "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9",
    Path(__file__).resolve().parents[1] / "corpus/metadata/fineweb2-af9c133-config-inventory.json",
)


def verify_config_inventory(
    path: Path, source: dict[str, Any], eligible: list[str],
) -> dict[str, str]:
    """Verify resolver output against pinned, metadata-only advertised configs."""
    inventory, fingerprint = read_json_document(path)
    validate_config_inventory_document(inventory, source, eligible)
    return fingerprint


def validate_config_inventory_document(inventory, source, eligible) -> None:
    for field in ("dataset_id", "revision"):
        if inventory.get(field) != source.get(field):
            raise ValueError(f"config inventory has stale {field}")
    advertised = inventory.get("advertised_configs")
    if not isinstance(advertised, list) or not advertised:
        raise ValueError("config inventory requires advertised_configs")
    selected = resolve_multilingual_configs(advertised)
    if selected != inventory.get("multilingual_selected_configs"):
        raise ValueError("config inventory selector does not reproduce")
    if inventory.get("metadata_only") is not True or inventory.get("source_approval") is not False or inventory.get("raw_records_read") != 0:
        raise ValueError("config inventory must be metadata-only, not an approval")
    if sorted(eligible) != selected:
        raise ValueError("pinned config inventory differs from live resolver")


def load_config_plan(
    path: Path, source: dict[str, Any], eligible: list[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Bind an explicit bounded subset to a source and pinned revision.

    This plan is not a source approval. Only listed eligible configurations can
    be streamed, with deterministic order and independently bounded raw scans.
    """
    plan, fingerprint = read_json_document(path)
    return validate_config_plan_document(plan, source, eligible), fingerprint


def validate_config_plan_document(plan, source, eligible) -> list[dict[str, Any]]:
    expected = {
        "schema_version": CONFIG_PLAN_SCHEMA,
        "source_id": source["source_id"],
        "dataset_id": source["dataset_id"],
        "revision": source["revision"],
        "split": source.get("split", "train"),
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"config plan {key} does not match pinned source")
    configs = plan.get("configs")
    if not isinstance(configs, list) or not configs:
        raise ValueError("config plan requires a nonempty ordered configs list")
    selected = []
    seen = set()
    for entry in configs:
        if not isinstance(entry, dict):
            raise ValueError("config plan entry must be an object")
        name = entry.get("config")
        if not isinstance(name, str) or name not in eligible or name in seen:
            raise ValueError(f"invalid, excluded, or duplicate config: {name}")
        seen.add(name)
        limit = entry.get("max_records")
        scan = entry.get("max_scanned_records")
        text_bytes = entry.get("max_text_bytes")
        if type(limit) is not int or limit <= 0 or type(scan) is not int or scan < limit:
            raise ValueError("config plan requires positive max_records and max_scanned_records >= max_records")
        if text_bytes is not None and (type(text_bytes) is not int or text_bytes <= 0):
            raise ValueError("max_text_bytes must be a positive integer if provided")
        selected.append(dict(config=name, max_records=limit,
                             max_scanned_records=scan, max_text_bytes=text_bytes))
    return selected


EXPORT_MANIFEST_VERSION = "agi-hf-staging-export-v2"

def approval_binding(source, approvals):
    if not source_is_approved(source["source_id"], approvals, source=source):
        raise PermissionError("source has no current pinned approval")
    row = next(r for r in approvals["approved_sources"] if isinstance(r, dict) and r.get("source_id") == source["source_id"])
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"approval_id": row["approval_id"], "approval_record_sha256": hashlib.sha256(payload).hexdigest()}


def export_source(
    source: dict[str, Any],
    output_path: Path,
    *,
    approvals: dict[str, Any],
    max_records: int = 0,
    expected_language: str | None = None,
    min_language_score: float = 0.0,
    mapping_registry: dict[tuple[str, str], dict[str, Any]] | None = None,
    config_plan_path: Path | None = None,
    config_inventory_path: Path | None = None,
) -> dict[str, Any]:
    source_id = source["source_id"]
    if type(max_records) is not int or max_records < 0 or not math.isfinite(min_language_score) or min_language_score < 0:
        raise ValueError("max_records and min_language_score must be finite and non-negative")
    # No network resolution, row scan, or output before an actual source approval.
    if not source_is_approved(source_id, approvals, source=source):
        raise PermissionError(f"source {source_id} has no unique complete approval for its pinned source")
    binding = approval_binding(source, approvals)
    revision = source.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(f"source {source_id} has no pinned 40-character revision")
    if source.get("access_status") != "public":
        raise PermissionError(f"source {source_id} access status is not public")

    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path} or its manifest")
    selector = source.get("config")
    split = source.get("split", "train")
    resolved_configs = None
    if selector == MULTILINGUAL_SELECTOR:
        resolved_configs = get_resolved_multilingual_configs(source["dataset_id"], revision)
        eligible = resolved_configs
    else:
        eligible = [selector or "default"]
    inventory_hash = None
    inventory_document = None
    if config_inventory_path is None and (
        source["dataset_id"], revision
    ) == PINNED_FINEWEB2_INVENTORY[:2] and selector == MULTILINGUAL_SELECTOR:
        config_inventory_path = PINNED_FINEWEB2_INVENTORY[2]
    if config_inventory_path is not None:
        if selector != MULTILINGUAL_SELECTOR:
            raise ValueError("config inventory is only applicable to a multilingual selector")
        inventory_document = config_inventory_path.read_bytes().decode("utf-8")
        inventory, inventory_hash = parse_json_document(inventory_document.encode("utf-8"))
        validate_config_inventory_document(inventory, source, eligible)
    plan_hash = None
    plan_document = None
    if config_plan_path is not None:
        if selector != MULTILINGUAL_SELECTOR:
            raise ValueError("config plan is only applicable to a multilingual selector")
        plan_document = config_plan_path.read_bytes().decode("utf-8")
        plan, plan_hash = parse_json_document(plan_document.encode("utf-8"))
        selections = validate_config_plan_document(plan, source, eligible)
        # A global cap smaller than the plan's sum would silently starve later configs.
        if max_records and max_records < sum(entry["max_records"] for entry in selections):
            raise ValueError("global max_records cannot cover the config plan")
    else:
        selections = [
            dict(config=name, max_records=None, max_scanned_records=None, max_text_bytes=None)
            for name in eligible
        ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = text_bytes = skipped = scanned = 0
    output_hash = hashlib.sha256()
    config_stats = []
    output_created = manifest_created = False
    try:
        with output_path.open("xb") as output:
            output_created = True
            for entry in selections:
                name = entry["config"]
                stats = dict(config=name, scanned_records=0, exported_records=0,
                             exported_text_bytes=0, skipped_records=0,
                             skipped_language=0, skipped_score=0, skipped_empty=0,
                             skipped_byte_cap=0, status="not_started")
                config_stats.append(stats)
                if max_records and count >= max_records:
                    stats["status"] = "global_limit_not_started"
                    continue
                raw_iter = iter(iter_dataset_records(
                    source["dataset_id"], revision, name, split
                ))
                try:
                    while True:
                        if max_records and count >= max_records:
                            stats["status"] = "global_limit"
                            break
                        if entry["max_records"] is not None and stats["exported_records"] >= entry["max_records"]:
                            stats["status"] = "config_record_limit"
                            break
                        if entry["max_scanned_records"] is not None and stats["scanned_records"] >= entry["max_scanned_records"]:
                            stats["status"] = "config_scan_limit"
                            break
                        if entry["max_text_bytes"] is not None and stats["exported_text_bytes"] >= entry["max_text_bytes"]:
                            stats["status"] = "config_byte_limit"
                            break
                        try:
                            raw = next(raw_iter)
                        except StopIteration:
                            stats["status"] = "exhausted"
                            break
                        stats["scanned_records"] += 1
                        scanned += 1
                        reason = None
                        if expected_language and raw.get("language") != expected_language:
                            reason = "skipped_language"
                        else:
                            language_score = raw.get("language_score")
                            if language_score is None:
                                if min_language_score > 0:
                                    reason = "skipped_score"
                            else:
                                try:
                                    score = float(language_score)
                                except (TypeError, ValueError, OverflowError):
                                    score = math.nan
                                if not math.isfinite(score) or score < min_language_score:
                                    reason = "skipped_score"
                        if reason is None:
                            normalized = normalize_export_record(
                                raw, source, mapping_registry=mapping_registry
                            )
                            if normalized is None:
                                reason = "skipped_empty"
                            else:
                                encoded = normalized["text"].encode("utf-8")
                                if entry["max_text_bytes"] is not None and (
                                    stats["exported_text_bytes"] + len(encoded) > entry["max_text_bytes"]
                                ):
                                    reason = "skipped_byte_cap"
                        if reason is not None:
                            skipped += 1
                            stats["skipped_records"] += 1
                            stats[reason] += 1
                            continue
                        # The iterator config is trusted only as retrieval provenance;
                        # upstream row language/script claims remain separate.
                        normalized["source_provenance"] = {
                            "dataset_id": source["dataset_id"],
                            "revision": revision,
                            "config": name,
                            "split": split,
                        }
                        line = (json.dumps(normalized, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                        output.write(line)
                        output_hash.update(line)
                        count += 1
                        text_bytes += len(encoded)
                        stats["exported_records"] += 1
                        stats["exported_text_bytes"] += len(encoded)
                finally:
                    close = getattr(raw_iter, "close", None)
                    if close is not None:
                        close()

        result = {
            "manifest_version": EXPORT_MANIFEST_VERSION,
            "approval_binding": binding,
            "max_records": max_records,
            "config_inventory_document_utf8": inventory_document,
            "config_plan_document_utf8": plan_document,
            "source_id": source_id,
            "dataset_id": source["dataset_id"],
            "revision": revision,
            "config_selector": selector,
            "resolved_configs": resolved_configs,
            "selected_configs": [entry["config"] for entry in selections],
            "config_inventory_fingerprints": inventory_hash,
            "config_plan_fingerprints": plan_hash,
            "config_limits": selections,
            "config_statistics": config_stats,
            "config_coverage": {
                "eligible": len(eligible),
                "selected": len(selections),
                "started": sum(row["status"] != "global_limit_not_started" for row in config_stats),
                "with_exported_records": sum(row["exported_records"] > 0 for row in config_stats),
            },
            "split": split,
            "scanned_records": scanned,
            "exported_records": count,
            "exported_text_bytes": text_bytes,
            "skipped_records": skipped,
            "staging_path": output_path.name,
            "staging_sha256": output_hash.hexdigest(),
            "approval_required": True,
            "manifest_path": manifest_path.name,
        }
        with manifest_path.open("x", encoding="utf-8") as manifest:
            manifest_created = True
            manifest.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except BaseException:
        if output_created:
            output_path.unlink(missing_ok=True)
        if manifest_created:
            manifest_path.unlink(missing_ok=True)
        raise
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--config-plan", type=Path, default=None, help="optional pinned multilingual subset and per-config scan/export caps; not an approval")
    parser.add_argument("--config-inventory", type=Path, default=None, help="optional pinned metadata-only advertised config inventory; default known FineWeb2 inventory is checked")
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
        config_plan_path=args.config_plan,
        config_inventory_path=args.config_inventory,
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
