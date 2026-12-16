"""Bounded Hugging Face streaming collector; acquired sources remain pending review."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SOURCE_METADATA_FIELDS = (
    "date", "dump", "file_path", "language_score", "language_script",
    "minhash_cluster_size", "top_langs", "score", "quality_score", "source",
    "toxicity", "domain", "paper_id", "authors", "year", "venue",
    "doi", "text_length",
)
LANGUAGE_ALIASES = {
    "zh": {"zh", "zh-cn", "zh-tw", "chinese", "cmn", "zho"},
    "en": {"en", "en-us", "en-gb", "english", "eng"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_value(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in list(value.items())[:100]}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in list(value)[:100]]
    return str(value)


def language_matches(value: Any, requested: str) -> bool:
    """Match ISO 639-1 and ISO 639-3 labels, including Mandarin cmn."""
    accepted = LANGUAGE_ALIASES[requested]
    values = value if isinstance(value, (list, tuple, set)) else [value]
    for item in values:
        if item is None:
            continue
        token = str(item).strip().casefold()
        if token in accepted:
            return True
        base = token.split("_", maxsplit=1)[0].split("-", maxsplit=1)[0]
        if base in accepted:
            return True
    return False


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def row_filter_reason(
    row: dict[str, Any],
    *,
    language: str = "all",
    language_field: str | None = None,
    min_language_score: float | None = None,
    min_quality_score: float | None = None,
    min_score: float | None = None,
    max_toxicity_score: float | None = None,
) -> str | None:
    """Return the first failed filter; explicitly requested metadata filters fail closed."""
    if language != "all" and not language_matches(row.get(language_field or ""), language):
        return "language"

    for reason, raw, threshold in (
        ("min_language_score", row.get("language_score"), min_language_score),
        ("min_quality_score", row.get("quality_score"), min_quality_score),
        ("min_score", row.get("score"), min_score),
    ):
        if threshold is not None:
            value = _numeric_value(raw)
            if value is None or value < threshold:
                return reason

    if max_toxicity_score is not None:
        toxicity = row.get("toxicity")
        raw = toxicity.get("score") if isinstance(toxicity, dict) else row.get("toxicity_score")
        value = _numeric_value(raw)
        if value is None or value > max_toxicity_score:
            return "max_toxicity_score"
    return None


def build_record(
    row: dict[str, Any],
    text: str,
    *,
    dataset: str,
    revision: str,
    config: str | None,
    split: str,
    language_filter: str,
    language_field: str | None,
    source_language: str | None,
    collected_at: str,
    declared_license: str | None = None,
    primary_category: str = "unspecified",
) -> dict[str, Any]:
    """Keep stable document identity, provenance and selected source audit metadata."""
    raw_language = (
        row.get(language_field)
        if language_field
        else _first_value(row, "language", "lang", "source_language")
    )
    if raw_language is None or raw_language == "":
        raw_language = source_language
    if isinstance(raw_language, (list, tuple, set)):
        source_languages = sorted({str(value).strip() for value in raw_language if value})
        normalized_language = (
            source_languages[0]
            if len(source_languages) == 1
            else ("mul" if source_languages else source_language)
        )
    else:
        normalized_language = str(raw_language) if raw_language else source_language
        source_languages = [normalized_language] if normalized_language else []

    normalized_text = text.strip()
    source_record_id = _first_value(row, "id", "document_id", "doc_id", "paper_id")
    content_sha256 = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
    source_metadata = {
        field: _json_safe(row[field])
        for field in SOURCE_METADATA_FIELDS
        if field in row and row[field] is not None
    }
    return {
        "text": normalized_text,
        "document_id": source_record_id or content_sha256,
        "source_record_id": source_record_id,
        "content_sha256": content_sha256,
        "text_characters": len(normalized_text),
        "text_bytes": len(normalized_text.encode("utf-8")),
        "document_url": _first_value(row, "url", "document_url", "source_url"),
        "title": _first_value(row, "title", "document_title"),
        "source_language": normalized_language,
        "source_languages": source_languages,
        "primary_category": primary_category,
        "source_record_metadata": source_metadata,
        "source": {
            "source_id": dataset,
            "source_url": f"https://huggingface.co/datasets/{dataset}",
            "dataset_revision": revision,
            "config": config,
            "split": split,
            "language_filter": language_filter,
            "collected_at": collected_at,
            "declared_license": declared_license,
            "license_review_status": "pending",
        },
    }


def validate_column_projection(
    columns: list[str] | None,
    *,
    text_fields: list[str],
    language: str,
    language_field: str | None,
    min_language_score: float | None,
    min_quality_score: float | None,
    min_score: float | None,
    max_toxicity_score: float | None,
) -> None:
    """Validate an explicit Parquet column projection against collector field dependencies."""
    if columns is None:
        return
    if not columns or any(not isinstance(column, str) or not column.strip() for column in columns):
        raise ValueError("column projection must contain non-empty column names")
    if len(columns) != len(set(columns)):
        raise ValueError("column projection must not contain duplicate names")

    selected = set(columns)
    required = set(text_fields)
    if language != "all" and language_field:
        required.add(language_field)
    if min_language_score is not None:
        required.add("language_score")
    if min_quality_score is not None:
        required.add("quality_score")
    if min_score is not None:
        required.add("score")
    if (
        max_toxicity_score is not None
        and "toxicity" not in selected
        and "toxicity_score" not in selected
    ):
        required.add("toxicity")

    missing = sorted(required - selected)
    if missing:
        raise ValueError(
            "column projection is missing required collector fields: " + ", ".join(missing)
        )


def load_source_stream(
    load_dataset,
    *,
    dataset: str,
    config: str | None,
    data_files: str | None,
    split: str,
    revision: str,
    columns: list[str] | None,
):
    """Load a pinned streaming dataset with optional Parquet column projection."""
    kwargs = {
        "name": config,
        "data_files": data_files,
        "split": split,
        "revision": revision,
        "streaming": True,
    }
    if columns is not None:
        kwargs["columns"] = columns
    return load_dataset(dataset, **kwargs)


def shuffle_source_stream(stream, *, seed: int, buffer_size: int):
    """Shuffle a streaming source with an explicit, memory-bounded buffer."""
    if buffer_size < 1:
        raise ValueError("shuffle buffer size must be positive")
    if hasattr(stream, "shuffle"):
        return stream.shuffle(seed=seed, buffer_size=buffer_size)
    return stream


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source-id")
    parser.add_argument("--data-files")
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--text-fields", nargs="+")
    parser.add_argument(
        "--columns",
        nargs="+",
        help="Explicit source columns to read; for Parquet this avoids downloading unused columns",
    )
    parser.add_argument("--category", default="unspecified")
    parser.add_argument("--language-field")
    parser.add_argument("--source-language", choices=("zh", "en", "und"))
    parser.add_argument("--declared-license")
    parser.add_argument("--language", choices=("zh", "en", "all"), default="all")
    parser.add_argument("--min-language-score", type=float)
    parser.add_argument("--min-quality-score", type=float)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--max-toxicity-score", type=float)
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--max-bytes", type=int, default=50 * 1024 * 1024)
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        help="Streaming shuffle buffer; defaults to min(max_records * 10, 10000)",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_records < 1 or args.max_bytes < 1:
        parser.error("record and byte limits must be positive")
    if args.shuffle_buffer_size is not None and args.shuffle_buffer_size < 1:
        parser.error("shuffle buffer size must be positive")
    shuffle_buffer_size = (
        args.shuffle_buffer_size
        if args.shuffle_buffer_size is not None
        else min(args.max_records * 10, 10_000)
    )
    if args.language != "all" and not args.language_field:
        parser.error("--language-field is required when --language is zh or en")
    for name in ("min_language_score", "min_quality_score", "min_score", "max_toxicity_score"):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be finite")
    if args.max_toxicity_score is not None and args.max_toxicity_score < 0:
        parser.error("--max-toxicity-score must be non-negative")
    try:
        validate_column_projection(
            args.columns,
            text_fields=args.text_fields or [args.text_field],
            language=args.language,
            language_field=args.language_field,
            min_language_score=args.min_language_score,
            min_quality_score=args.min_quality_score,
            min_score=args.min_score,
            max_toxicity_score=args.max_toxicity_score,
        )
    except ValueError as exc:
        parser.error(str(exc))

    filter_config = {
        "language": args.language,
        "language_field": args.language_field,
        "min_language_score": args.min_language_score,
        "min_quality_score": args.min_quality_score,
        "min_score": args.min_score,
        "max_toxicity_score": args.max_toxicity_score,
    }
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "dataset": args.dataset,
            "revision": args.revision,
            "config": args.config,
            "split": args.split,
            "source_language": args.source_language,
            "declared_license": args.declared_license,
            "filters": filter_config,
            "max_records": args.max_records,
            "max_bytes": args.max_bytes,
            "shuffle_buffer_size": shuffle_buffer_size,
            "columns": args.columns,
        }, ensure_ascii=False))
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install optional data dependencies: pip install -e '.[data]'") from exc

    stream = load_source_stream(
        load_dataset,
        dataset=args.dataset,
        config=args.config,
        data_files=args.data_files,
        split=args.split,
        revision=args.revision,
        columns=args.columns,
    )
    source_id = args.source_id or args.dataset
    stream = shuffle_source_stream(
        stream, seed=args.seed, buffer_size=shuffle_buffer_size
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = size = skipped_empty = 0
    skipped_by_filter: dict[str, int] = {}
    collected_at = datetime.now(UTC).isoformat()
    with args.output.open("w", encoding="utf-8") as handle:
        for row in stream:
            fields = args.text_fields or [args.text_field]
            parts = []
            for field in fields:
                value = row.get(field)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
            text = "\n\n".join(parts)
            if not text:
                skipped_empty += 1
                continue

            reason = row_filter_reason(
                row,
                language=args.language,
                language_field=args.language_field,
                min_language_score=args.min_language_score,
                min_quality_score=args.min_quality_score,
                min_score=args.min_score,
                max_toxicity_score=args.max_toxicity_score,
            )
            if reason is not None:
                skipped_by_filter[reason] = skipped_by_filter.get(reason, 0) + 1
                continue

            record = build_record(
                row,
                text,
                dataset=source_id,
                revision=args.revision,
                config=args.config,
                split=args.split,
                language_filter=args.language,
                language_field=args.language_field,
                source_language=args.source_language,
                declared_license=args.declared_license,
                primary_category=args.category,
                collected_at=collected_at,
            )
            line = json.dumps(record, ensure_ascii=False) + "\n"
            encoded = len(line.encode("utf-8"))
            if size + encoded > args.max_bytes:
                break
            handle.write(line)
            size += encoded
            count += 1
            if count >= args.max_records:
                break

    metadata = {
        "dataset": source_id,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "seed": args.seed,
        "shuffle_buffer_size": shuffle_buffer_size,
        "records": count,
        "bytes": size,
        "skipped_empty": skipped_empty,
        "skipped_by_filter": skipped_by_filter,
        "filters": filter_config,
        "columns": args.columns,
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
        "collected_at": datetime.now(UTC).isoformat(),
        "declared_license": args.declared_license,
        "primary_category": args.category,
        "license_review_status": "pending",
    }
    sidecar = args.output.with_suffix(args.output.suffix + ".metadata.json")
    sidecar.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
