"""Merge edited human-audit CSV annotations into the original sampled JSONL.

Export the first worksheet of the review workbook as UTF-8 CSV. This command
joins on stable document_id, preserves original text/provenance/weights, and
writes the schema consumed by evaluate_acquired_mixture_audit.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

CATEGORY_LABELS = {
    "zh-general", "en-general", "math-logic", "code",
    "science-tech", "books-encyclopedia", "education-tutorials",
    "other-languages", "uncertain",
}
FIELD_LABELS = {
    "audited_source_relevance": {"relevant", "partially_relevant", "irrelevant", "uncertain"},
    "audited_language": {"zh", "en", "mixed", "other", "uncertain"},
    "audited_quality": {"high", "medium", "low", "unusable", "uncertain"},
}
# Review packets include full source text even though only label columns are merged.
REVIEW_CSV_FIELD_LIMIT = 1024 * 1024


CSV_TO_JSON = {
    "人工类别": "audited_category",
    "来源相关性": "audited_source_relevance",
    "人工语言": "audited_language",
    "人工质量": "audited_quality",
    "审核备注": "audit_notes",
}


def load_original(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("document_id"), str):
                raise TypeError(f"{path}:{line_no}: expected object with string document_id")
            key = row["document_id"]
            if key in seen:
                raise ValueError(f"duplicate document_id in source sample: {key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("source sample is empty")
    return rows


def load_annotations(path: Path) -> dict[str, dict[str, str]]:
    annotations = {}
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, REVIEW_CSV_FIELD_LIMIT))
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"文档ID", *CSV_TO_JSON}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"annotation CSV missing columns: {sorted(missing)}")
            for line_no, row in enumerate(reader, 2):
                document_id = (row.get("文档ID") or "").strip()
                if not document_id:
                    raise ValueError(f"CSV row {line_no}: empty 文档ID")
                if document_id in annotations:
                    raise ValueError(f"CSV row {line_no}: duplicate 文档ID {document_id}")
                annotations[document_id] = {
                    target: (row.get(source) or "").strip()
                    for source, target in CSV_TO_JSON.items()
                }
    finally:
        csv.field_size_limit(previous_limit)
    return annotations


def merge_annotations(
    original_rows: list[dict[str, Any]],
    annotations: dict[str, dict[str, str]],
    require_complete: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    original_ids = {row["document_id"] for row in original_rows}
    extra_ids = sorted(set(annotations) - original_ids)
    if extra_ids:
        raise ValueError(f"annotation CSV contains {len(extra_ids)} unknown document IDs: {extra_ids[:5]}")
    merged = []
    labeled_fields = {field: 0 for field in (*CSV_TO_JSON.values(),)}
    fully_labeled = 0
    for row in original_rows:
        result = dict(row)
        values = annotations.get(row["document_id"], {})
        for field in CSV_TO_JSON.values():
            value = values.get(field, "")
            if value:
                if field == "audited_category" and value not in CATEGORY_LABELS:
                    raise ValueError(f"{row['document_id']}: invalid audited_category {value!r}")
                if field in FIELD_LABELS and value not in FIELD_LABELS[field]:
                    raise ValueError(f"{row['document_id']}: invalid {field} {value!r}")
                labeled_fields[field] += 1
                result[field] = value
            elif field in {"audited_category", *FIELD_LABELS.keys()}:
                result[field] = None
            else:
                result[field] = ""
        if (
            any(result.get(field) == "uncertain" for field in ("audited_category", *FIELD_LABELS))
            and not result.get("audit_notes", "").strip()
        ):
            raise ValueError(f"{row['document_id']}: uncertain label requires audit_notes")
        if all(result.get(field) for field in ("audited_category", *FIELD_LABELS)):
            fully_labeled += 1
        merged.append(result)

    if require_complete and fully_labeled != len(original_rows):
        raise ValueError(f"complete audit required: {fully_labeled}/{len(original_rows)} fully labeled")
    report = {
        "schema_version": "agi-100m-human-annotation-merge-v1",
        "source_sample_records": len(original_rows),
        "annotation_csv_records": len(annotations),
        "fully_labeled_records": fully_labeled,
        "unmatched_source_records": len(original_ids - set(annotations)),
        "labeled_field_counts": labeled_fields,
        "complete": fully_labeled == len(original_rows),
        "status": "merged_annotations_not_release_approval",
    }
    return merged, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="Original human-audit-sample.jsonl")
    parser.add_argument("--annotations-csv", type=Path, required=True, help="Edited first worksheet exported as CSV")
    parser.add_argument("--output", type=Path, required=True, help="Merged annotated JSONL")
    parser.add_argument("--report", type=Path, required=True, help="Merge coverage JSON report")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    original = load_original(args.sample)
    annotations = load_annotations(args.annotations_csv)
    merged, report = merge_annotations(original, annotations, args.require_complete)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
