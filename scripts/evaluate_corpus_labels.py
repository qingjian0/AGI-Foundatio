"""Score human-audited corpus labels against heuristic predictions."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def classification_metrics(
    pairs: list[tuple[str, str]], excluded: int = 0,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Return confusion-matrix metrics; optional weights expand stratified samples."""
    if weights is None:
        weights = [1.0] * len(pairs)
    if len(weights) != len(pairs):
        raise ValueError("weights must have one value per evaluated pair")
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("weights must be finite and positive")

    labels = sorted({label for pair in pairs for label in pair})
    matrix = {actual: {predicted: 0.0 for predicted in labels} for actual in labels}
    for (actual, predicted), weight in zip(pairs, weights):
        matrix[actual][predicted] += weight

    per_class = {}
    f1_values = []
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted_count = sum(matrix[actual][label] for actual in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": predicted_count,
        }
        if support:
            f1_values.append(f1)

    total = sum(weights)
    correct = sum(matrix[label][label] for label in labels)
    return {
        "labels": labels,
        "evaluated": len(pairs),
        "weighted_evaluated": total,
        "excluded": excluded,
        "coverage": len(pairs) / (len(pairs) + excluded)
        if len(pairs) + excluded else 0.0,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "per_class": per_class,
        "confusion_matrix": {
            "axis_order": "rows=true_label, columns=predicted_label",
            "weighted_counts": matrix,
        },
    }


def load_audit_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} must contain a JSON object")
            rows.append(row)
    return rows


def score_field(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    pairs = []
    weights = []
    excluded = Counter()
    excluded_weight = 0.0
    total_weight = 0.0
    predicted_key = f"predicted_{field}"
    audited_key = f"audited_{field}"
    for index, row in enumerate(rows, start=1):
        weight = float(row.get("audit_sampling_weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"row {index} has invalid audit_sampling_weight")
        total_weight += weight
        predicted = row.get(predicted_key)
        audited = row.get(audited_key)
        reason = None
        if not isinstance(predicted, str) or not predicted:
            reason = "missing_prediction"
        elif not isinstance(audited, str) or not audited:
            reason = "unlabeled"
        elif audited == "uncertain":
            reason = "uncertain"
        if reason:
            excluded[reason] += 1
            excluded_weight += weight
        else:
            pairs.append((audited, predicted))
            weights.append(weight)

    weighted = classification_metrics(pairs, excluded=sum(excluded.values()), weights=weights)
    sample = classification_metrics(pairs, excluded=sum(excluded.values()))
    return {
        **sample,
        "population_weighted": weighted,
        "weighted_coverage": (
            weighted["weighted_evaluated"] / total_weight if total_weight else 0.0
        ),
        "weighted_excluded": excluded_weight,
        "total_expansion_weight": total_weight,
        "excluded_by_reason": dict(sorted(excluded.items())),
        "label_field": field,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="JSONL produced by scripts/audit_corpus.py and human-labeled")
    parser.add_argument("--output", type=Path, required=True, help="JSON metrics report")
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    rows = load_audit_rows(args.input)
    if not rows:
        raise ValueError("audit input contains no records")
    report = {
        "method": "human-label-vs-prediction-confusion-matrix",
        "input": str(args.input),
        "records": len(rows),
        "language": score_field(rows, "language"),
        "domain": score_field(rows, "domain"),
        "interpretation": (
            "Unweighted metrics describe the realized audit sample. population_weighted "
            "metrics expand each sampled row by its predicted language×domain stratum's "
            "population/sample ratio. Unlabeled and uncertain labels are excluded from "
            "classification scores and separately reported; weighted_coverage accounts "
            "for their expansion weights. Estimates remain conditional on the audited corpus."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "records": len(rows),
        "language_evaluated": report["language"]["evaluated"],
        "domain_evaluated": report["domain"]["evaluated"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
