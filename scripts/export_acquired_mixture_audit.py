"""Export provenance-preserving CSV packets for acquired-mixture human review."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "文档ID",
    "标题",
    "正文",
    "来源ID",
    "配置",
    "来源版本",
    "来源URL",
    "内容SHA256",
    "预测类别",
    "审核分层",
    "分层总体量",
    "抽样权重",
    "人工类别",
    "来源相关性",
    "人工语言",
    "人工质量",
    "审核备注",
]
CATEGORY_LABELS = {
    "zh-general",
    "en-general",
    "math-logic",
    "code",
    "science-tech",
    "books-encyclopedia",
    "education-tutorials",
    "other-languages",
}
RELEVANCE_LABELS = {"relevant", "partially_relevant", "irrelevant", "uncertain"}
LANGUAGE_LABELS = {"zh", "en", "mixed", "other", "uncertain"}
QUALITY_LABELS = {"high", "medium", "low", "unusable", "uncertain"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sample(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_no}: expected object")
            doc = row.get("document_id")
            if not isinstance(doc, str) or not doc.strip():
                raise ValueError(f"{path}:{line_no}: document_id required")
            if doc in seen:
                raise ValueError(f"{path}:{line_no}: duplicate document_id {doc}")
            if not isinstance(row.get("text"), str):
                raise TypeError(f"{path}:{line_no}: text must be string")
            src = row.get("source")
            if not isinstance(src, dict):
                raise TypeError(f"{path}:{line_no}: source must be object")
            for key in ("source_id", "dataset_revision"):
                if not isinstance(src.get(key), str) or not src[key]:
                    raise ValueError(f"{path}:{line_no}: source.{key} required")
            if not isinstance(row.get("audit_stratum"), str) or not row["audit_stratum"]:
                raise ValueError(f"{path}:{line_no}: audit_stratum required")
            # The sampler uses default-config for sources with no named configuration.
            # Accept explicit null only with the exact corresponding stratum.
            if "config" in src and src["config"] is None:
                expected = f"{row.get('primary_category')}|{src['source_id']}|default-config"
                if row["audit_stratum"] != expected:
                    raise ValueError(f"{path}:{line_no}: source.config and stratum disagree")
            elif not isinstance(src.get("config"), str) or not src["config"].strip():
                raise ValueError(f"{path}:{line_no}: source.config required")
            weight = row.get("audit_sampling_weight")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
                raise ValueError(f"{path}:{line_no}: invalid audit_sampling_weight")
            if row.get("primary_category") not in CATEGORY_LABELS:
                raise ValueError(f"{path}:{line_no}: invalid primary_category")
            seen.add(doc)
            rows.append(row)
    if not rows:
        raise ValueError("audit sample is empty")
    return rows


def csv_row(row: dict[str, Any]) -> dict[str, Any]:
    src = row["source"]
    return {
        "文档ID": row["document_id"],
        "标题": row.get("title", ""),
        "正文": row["text"],
        "来源ID": src.get("source_id", ""),
        "配置": src["config"] if src["config"] is not None else "default-config",
        "来源版本": src.get("dataset_revision", ""),
        "来源URL": src.get("source_url", ""),
        "内容SHA256": row.get("content_sha256", ""),
        "预测类别": row.get("primary_category", ""),
        "审核分层": row["audit_stratum"],
        "分层总体量": row.get("audit_stratum_population", ""),
        "抽样权重": row["audit_sampling_weight"],
        "人工类别": "",
        "来源相关性": "",
        "人工语言": "",
        "人工质量": "",
        "审核备注": "",
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(row) for row in rows)


def export_packets(
    sample_path: Path,
    output_dir: Path,
    *,
    double_review_fraction: float = 0.20,
    seed: int = 20261219,
) -> dict[str, Any]:
    if not 0.0 < double_review_fraction <= 1.0:
        raise ValueError("double_review_fraction must be in (0, 1]")
    rows = load_sample(sample_path)
    strata = defaultdict(list)
    for row in rows:
        strata[row["audit_stratum"]].append(row)

    second = []
    strata_report = {}
    for name, members in sorted(strata.items()):
        count = min(len(members), max(1, round(len(members) * double_review_fraction)))
        selected = sorted(
            members,
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['document_id']}".encode()
            ).hexdigest(),
        )[:count]
        second.extend(selected)
        strata_report[name] = {
            "sample_rows": len(members),
            "second_reviewer_rows": count,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    primary_path = output_dir / "reviewer-a-600.csv"
    second_path = output_dir / "reviewer-b-double-review.csv"
    write_csv(primary_path, rows)
    write_csv(second_path, second)

    report = {
        "schema_version": "agi-100m-human-review-packets-v1",
        "status": "annotation_packets_only_no_labels_or_release_approval",
        "source_sample": sample_path.name,
        "source_sample_sha256": sha256_file(sample_path),
        "sample_records": len(rows),
        "strata_count": len(strata),
        "double_review_fraction": double_review_fraction,
        "double_review_seed": seed,
        "reviewer_a_csv": primary_path.name,
        "reviewer_b_csv": second_path.name,
        "reviewer_b_records": len(second),
        "strata": strata_report,
        "merge_contract": {
            "script": "scripts/merge_human_audit_annotations.py",
            "required_columns": [
                "文档ID",
                "人工类别",
                "来源相关性",
                "人工语言",
                "人工质量",
                "审核备注",
            ],
            "category_labels": sorted(CATEGORY_LABELS),
            "source_relevance_labels": sorted(RELEVANCE_LABELS),
            "language_labels": sorted(LANGUAGE_LABELS),
            "quality_labels": sorted(QUALITY_LABELS),
            "uncertain_requires_audit_notes": True,
        },
        "workflow": (
            "Annotate A and B independently; preserve both raw CSVs; "
            "adjudicate disagreements into a separate final CSV; "
            "merge only the adjudicated CSV into the immutable source JSONL."
        ),
    }
    manifest_path = output_dir / "review-packet-manifest.json"
    manifest_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--double-review-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    report = export_packets(
        args.input,
        args.output_dir,
        double_review_fraction=args.double_review_fraction,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "sample_records": report["sample_records"],
                "strata_count": report["strata_count"],
                "reviewer_b_records": report["reviewer_b_records"],
                "manifest": str(args.output_dir / "review-packet-manifest.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
