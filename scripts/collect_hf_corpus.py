"""Bounded Hugging Face streaming collector; acquired sources remain pending review."""
from __future__ import annotations

from __future__ import annotations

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--language-field")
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
                          "max_records": args.max_records, "max_bytes": args.max_bytes}))
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install optional data dependencies: pip install -e '.[data]'") from exc
    stream = load_dataset(args.dataset, name=args.config, split=args.split,
                          revision=args.revision, streaming=True)
    if hasattr(stream, "shuffle"):
        stream = stream.shuffle(seed=args.seed, buffer_size=min(args.max_records * 10, 10_000))
    accepted = {"zh": {"zh", "zh-cn", "zh-tw", "chinese"},
                "en": {"en", "en-us", "en-gb", "english"}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = size = skipped_empty = skipped_language = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for row in stream:
            value = row.get(args.text_field)
            if not isinstance(value, str) or not value.strip():
                skipped_empty += 1
                continue
            if (
                args.language != "all"
                and str(row.get(args.language_field, "")).casefold() not in accepted[args.language]
            ):
                    skipped_language += 1
                    continue
            record = {"text": value.strip(), "source": {
                "source_id": args.dataset,
                "source_url": f"https://huggingface.co/datasets/{args.dataset}",
                "dataset_revision": args.revision, "config": args.config, "split": args.split,
                "language_filter": args.language,
                "collected_at": datetime.now(UTC).isoformat(),
                "license_review_status": "pending",
            }}
            line = json.dumps(record, ensure_ascii=False) + "\n"
            encoded = len(line.encode("utf-8"))
            if size + encoded > args.max_bytes:
                break
            handle.write(line)
            size += encoded
            count += 1
            if count >= args.max_records:
                break
    metadata = {"dataset": args.dataset, "config": args.config, "split": args.split,
                "revision": args.revision, "seed": args.seed, "records": count, "bytes": size,
                "skipped_empty": skipped_empty, "skipped_language": skipped_language,
                "output": str(args.output), "output_sha256": sha256_file(args.output),
                "collected_at": datetime.now(UTC).isoformat(),
                "license_review_status": "pending"}
    sidecar = args.output.with_suffix(args.output.suffix + ".metadata.json")
    sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
