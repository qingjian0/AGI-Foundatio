"""Evaluate human annotations from audit_acquired_mixture.py output."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CATEGORY_LABELS = {
    "zh-general", "en-general", "math-logic", "code",
    "science-tech", "books-encyclopedia", "education-tutorials",
    "other-languages",
}
ANNOTATION_LABELS = {
    "audited_source_relevance": {
        "relevant", "partially_relevant", "irrelevant", "uncertain",
    },
    "audited_language": {"zh", "en", "mixed", "other", "uncertain"},
    "audited_quality": {"high", "medium", "low", "unusable", "uncertain"},
}


def validate_row(row: dict[str, Any], index: int) -> None:
    if not isinstance(row, dict):
        raise TypeError(f"row {index} must be a JSON object")
    predicted = row.get("primary_category")
    if predicted is not None and str(predicted).strip() and (
        not isinstance(predicted, str) or predicted.strip() not in CATEGORY_LABELS
    ):
        raise ValueError(f"row {index} has invalid primary_category: {predicted!r}")

    audited = row.get("audited_category")
    if audited is not None and str(audited).strip() and (
        not isinstance(audited, str) or audited.strip() not in CATEGORY_LABELS | {"uncertain"}
    ):
        raise ValueError(f"row {index} has invalid audited_category: {audited!r}")

    has_uncertain = audited == "uncertain"
    for field, allowed in ANNOTATION_LABELS.items():
        value = row.get(field)
        if value is not None and str(value).strip():
            if not isinstance(value, str) or value.strip() not in allowed:
                raise ValueError(f"row {index} has invalid {field}: {value!r}")
            has_uncertain = has_uncertain or value.strip() == "uncertain"

    notes = row.get("audit_notes", "")
    if not isinstance(notes, str):
        raise TypeError(f"row {index} has invalid audit_notes: expected a string")
    if has_uncertain and not notes.strip():
        raise ValueError(f"row {index} uses uncertain without audit_notes")



def _weight(row: dict[str, Any], index: int) -> float:
    raw_value = row.get("audit_sampling_weight", 1.0)
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise TypeError(f"row {index} has invalid audit_sampling_weight")
    value = float(raw_value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"row {index} has invalid audit_sampling_weight")
    return value


def classification_metrics(
    pairs: list[tuple[str, str]], weights: list[float]
) -> dict[str, Any]:
    if len(pairs) != len(weights):
        raise ValueError("weights must have one value per evaluated pair")
    labels = sorted({label for pair in pairs for label in pair})
    matrix = {actual: {predicted: 0.0 for predicted in labels} for actual in labels}
    for (actual, predicted), weight in zip(pairs, weights):
        matrix[actual][predicted] += weight

    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted_count = sum(matrix[actual][label] for actual in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support_weighted": support, "predicted_weighted": predicted_count,
        }
        if support:
            f1_values.append(f1)

    total_weight = sum(weights)
    correct_weight = sum(matrix[label][label] for label in labels)
    return {
        "evaluated_records": len(pairs),
        "evaluated_population_weight": total_weight,
        "accuracy": correct_weight / total_weight if total_weight else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": {
            "axis_order": "rows=true_audited_category, columns=predicted_primary_category",
            "weighted_counts": matrix,
        },
    }


def evaluate_category(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: list[tuple[str, str]] = []
    weights: list[float] = []
    excluded: Counter[str] = Counter()
    excluded_weight: Counter[str] = Counter()
    total_weight = 0.0
    for index, row in enumerate(rows, 1):
        weight = _weight(row, index)
        total_weight += weight
        predicted = row.get("primary_category")
        audited = row.get("audited_category")
        reason = None
        if not isinstance(predicted, str) or not predicted.strip():
            reason = "missing_prediction"
        elif not isinstance(audited, str) or not audited.strip():
            reason = "unlabeled"
        elif audited.strip().lower() == "uncertain":
            reason = "uncertain"
        if reason:
            excluded[reason] += 1
            excluded_weight[reason] += weight
        else:
            pairs.append((audited.strip(), predicted.strip()))
            weights.append(weight)

    result = classification_metrics(pairs, weights)
    result.update({
        "population_weighted_coverage": sum(weights) / total_weight if total_weight else 0.0,
        "excluded_records": dict(sorted(excluded.items())),
        "excluded_population_weight": dict(sorted(excluded_weight.items())),
        "total_population_weight": total_weight,
    })
    return result


def summarize_annotation(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    weighted: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    excluded_weight: Counter[str] = Counter()
    total_weight = 0.0
    labeled_weight = 0.0
    labeled_records = 0
    for index, row in enumerate(rows, 1):
        weight = _weight(row, index)
        total_weight += weight
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            reason = "unlabeled"
        elif value.strip().lower() == "uncertain":
            reason = "uncertain"
        else:
            label = value.strip()
            counts[label] += 1
            weighted[label] += weight
            labeled_weight += weight
            labeled_records += 1
            continue
        excluded[reason] += 1
        excluded_weight[reason] += weight
    return {
        "field": field,
        "labeled_records": labeled_records,
        "unweighted_coverage": labeled_records / len(rows) if rows else 0.0,
        "population_weighted_coverage": labeled_weight / total_weight if total_weight else 0.0,
        "unweighted_counts": dict(sorted(counts.items())),
        "population_weighted_counts": dict(sorted(weighted.items())),
        "excluded_records": dict(sorted(excluded.items())),
        "excluded_population_weight": dict(sorted(excluded_weight.items())),
    }


def summarize_sources(rows: list[dict[str, Any]]) -> dict[str, Any]:
    docs: Counter[str] = Counter()
    population: Counter[str] = Counter()
    statuses: dict[str, Counter[str]] = defaultdict(Counter)
    for index, row in enumerate(rows, 1):
        weight = _weight(row, index)
        source = row.get("source") if isinstance(row.get("source"), dict) else {}
        source_id = str(source.get("source_id") or "missing-source")
        status = str(source.get("license_review_status") or "missing")
        docs[source_id] += 1
        population[source_id] += weight
        statuses[source_id][status] += 1
    return {
        source_id: {
            "sampled_documents": docs[source_id],
            "represented_population_weight": population[source_id],
            "license_review_status_sample_counts": dict(sorted(statuses[source_id].items())),
        }
        for source_id in sorted(docs)
    }


def evaluate_rows(rows: list[dict[str, Any]], input_path: str = "") -> dict[str, Any]:
    if not rows:
        raise ValueError("audit input contains no records")
    for index, row in enumerate(rows, 1):
        validate_row(row, index)
    return {
        "schema_version": "agi-100m-acquired-mixture-audit-evaluation-v1",
        "method": "human-annotations-vs-acquisition-category-and-weighted-annotation-summary",
        "input": input_path,
        "records": len(rows),
        "category_classification": evaluate_category(rows),
        "annotation_summaries": {
            field: summarize_annotation(rows, field)
            for field in ("audited_source_relevance", "audited_language", "audited_quality")
        },
        "sources": summarize_sources(rows),
        "interpretation": (
            "Category metrics compare audited_category (true label) with primary_category "
            "(acquisition label). Annotation distributions use audit_sampling_weight to "
            "expand category×source×config strata. Unlabeled and uncertain values are "
            "excluded from their respective summaries and reported separately. These "
            "estimates describe only the input acquisition snapshot."
        ),
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} must contain a JSON object")
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Human-labeled JSONL from audit_acquired_mixture.py")
    parser.add_argument("--output", type=Path, required=True, help="JSON evaluation report")
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    report = evaluate_rows(load_rows(args.input), str(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "records": report["records"],
        "category_evaluated": report["category_classification"]["evaluated_records"],
        "category_weighted_coverage": report["category_classification"][
            "population_weighted_coverage"
        ],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
