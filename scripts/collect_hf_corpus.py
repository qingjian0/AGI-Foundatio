"""Bounded Hugging Face streaming collector; acquired sources remain pending review."""
import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_value(row: dict, *keys: str):
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def build_record(
    row: dict, text: str, *, dataset: str, revision: str, config: str | None,
    split: str, language_filter: str, language_field: str | None,
    source_language: str | None, collected_at: str,
    declared_license: str | None = None, primary_category: str = "unspecified",
) -> dict:
    """Keep document-level provenance without copying the full source row."""
    raw_language = (
        row.get(language_field) if language_field else
        _first_value(row, "language", "lang", "source_language")
    )
    if raw_language is None or raw_language == "":
        raw_language = source_language
    if isinstance(raw_language, (list, tuple, set)):
        source_languages = sorted({str(value).strip() for value in raw_language if value})
        normalized_language = (
            source_languages[0] if len(source_languages) == 1
            else ("mul" if source_languages else source_language)
        )
    else:
        normalized_language = str(raw_language) if raw_language else source_language
        source_languages = [normalized_language] if normalized_language else []
    normalized_text = text.strip()
    source_record_id = _first_value(row, "id", "document_id", "doc_id")
    content_sha256 = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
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
    parser.add_argument("--category", default="unspecified")
    parser.add_argument("--language-field")
    parser.add_argument("--source-language", choices=("zh", "en", "und"))
    parser.add_argument("--declared-license")
    parser.add_argument("--language", choices=("zh", "en", "all"), default="all")
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--max-bytes", type=int, default=50 * 1024 * 1024)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_records < 1 or args.max_bytes < 1:
        parser.error("record and byte limits must be positive")
    if args.language != "all" and not args.language_field:
        parser.error("--language-field is required when --language is zh or en")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "dataset": args.dataset, "revision": args.revision,
                          "config": args.config, "split": args.split, "language": args.language,
                          "source_language": args.source_language,
                          "declared_license": args.declared_license,
                          "max_records": args.max_records, "max_bytes": args.max_bytes}))
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install optional data dependencies: pip install -e '.[data]'") from exc
    stream = load_dataset(args.dataset, name=args.config, data_files=args.data_files,
                          split=args.split, revision=args.revision, streaming=True)
    source_id = args.source_id or args.dataset
    if hasattr(stream, "shuffle"):
        stream = stream.shuffle(seed=args.seed, buffer_size=min(args.max_records * 10, 10_000))
    accepted = {"zh": {"zh", "zh-cn", "zh-tw", "chinese"},
                "en": {"en", "en-us", "en-gb", "english"}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = size = skipped_empty = skipped_language = 0
    collected_at = datetime.now(UTC).isoformat()
    with args.output.open("w", encoding="utf-8") as handle:
        for row in stream:
            fields = args.text_fields or [args.text_field]
            parts = []
            for field in fields:
                value = row.get(field)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
            value = "\n\n".join(parts)
            if not value:
                skipped_empty += 1
                continue
            if (
                args.language != "all"
                and str(row.get(args.language_field, "")).casefold() not in accepted[args.language]
            ):
                skipped_language += 1
                continue
            record = build_record(
                row, value, dataset=source_id, revision=args.revision,
                config=args.config, split=args.split, language_filter=args.language,
                language_field=args.language_field, source_language=args.source_language,
                declared_license=args.declared_license,
                primary_category=args.category, collected_at=collected_at,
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
    metadata = {"dataset": source_id, "config": args.config, "split": args.split,
                "revision": args.revision, "seed": args.seed, "records": count, "bytes": size,
                "skipped_empty": skipped_empty, "skipped_language": skipped_language,
                "output": str(args.output), "output_sha256": sha256_file(args.output),
                "collected_at": datetime.now(UTC).isoformat(),
                "declared_license": args.declared_license,
                "primary_category": args.category,
                "license_review_status": "pending"}
    sidecar = args.output.with_suffix(args.output.suffix + ".metadata.json")
    sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
