"""Build shrinkage-stabilized, population-weighted quality feedback from audited samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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
QUALITY_LABELS = {"high", "medium", "low", "unusable"}
RELEVANCE_LABELS = {"relevant", "partially_relevant", "irrelevant"}
LANGUAGE_LABELS = {"zh", "en", "mixed", "other"}
AUDIT_REPORT_SCHEMA = "agi-100m-acquired-mixture-human-audit-v1"
FEEDBACK_SCHEMA = "agi-100m-weighted-audit-feedback-v1"


def _weight(row: dict[str, Any], index: int) -> float:
    value = row.get("audit_sampling_weight")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"row {index} has invalid audit_sampling_weight")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"row {index} has invalid audit_sampling_weight")
    return result


def _optional_label(
    row: dict[str, Any], field: str, allowed: set[str], index: int
) -> str | None:
    value = row.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str) or value.strip() not in allowed | {"uncertain"}:
        raise ValueError(f"row {index} has invalid {field}: {value!r}")
    return value.strip()


def _validate_row(row: dict[str, Any], index: int) -> None:
    if not isinstance(row, dict):
        raise TypeError(f"row {index} must be an object")
    category = row.get("primary_category")
    if not isinstance(category, str) or category not in CATEGORY_LABELS:
        raise ValueError(f"row {index} has invalid primary_category: {category!r}")
    source = row.get("source")
    if not isinstance(source, dict):
        raise TypeError(f"row {index} source must be an object")
    for field in ("source_id", "config", "license_review_status"):
        if not isinstance(source.get(field), str) or not source[field].strip():
            raise ValueError(f"row {index} source.{field} is required")
    _optional_label(row, "audited_category", CATEGORY_LABELS, index)
    _optional_label(row, "audited_source_relevance", RELEVANCE_LABELS, index)
    _optional_label(row, "audited_language", LANGUAGE_LABELS, index)
    _optional_label(row, "audited_quality", QUALITY_LABELS, index)
    notes = row.get("audit_notes", "")
    if not isinstance(notes, str):
        raise TypeError(f"row {index} audit_notes must be a string")
    has_uncertain = any(
        row.get(field) == "uncertain"
        for field in (
            "audited_category",
            "audited_source_relevance",
            "audited_language",
            "audited_quality",
        )
    )
    if has_uncertain and not notes.strip():
        raise ValueError(f"row {index} uses uncertain without audit_notes")


def _validate_report_binding(
    rows: list[dict[str, Any]], audit_report: dict[str, Any]
) -> None:
    if audit_report.get("schema_version") != AUDIT_REPORT_SCHEMA:
        raise ValueError("audit report has an unsupported schema_version")
    if audit_report.get("status") != "sample_manifest_only_pending_human_review":
        raise ValueError("audit report status is not a recognized sample manifest")
    if audit_report.get("sample_count") != len(rows):
        raise ValueError("audit report sample_count does not match annotated JSONL")
    strata = audit_report.get("strata")
    if not isinstance(strata, dict) or not strata:
        raise ValueError("audit report requires non-empty strata")
    sampled_counts: Counter[str] = Counter()
    populations = 0
    for name, spec in strata.items():
        if not isinstance(spec, dict):
            raise TypeError(f"audit report stratum {name!r} must be an object")
        population = spec.get("population")
        sampled = spec.get("sampled")
        weight = spec.get("sampling_weight")
        if (
            isinstance(population, bool)
            or not isinstance(population, int)
            or population <= 0
            or isinstance(sampled, bool)
            or not isinstance(sampled, int)
            or sampled <= 0
            or isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or float(weight) <= 0
        ):
            raise ValueError(f"audit report stratum {name!r} has invalid counts or weight")
        populations += population
        sampled_counts[name] = sampled

    observed_counts: Counter[str] = Counter()
    for index, row in enumerate(rows, 1):
        stratum_name = row.get("audit_stratum")
        if not isinstance(stratum_name, str) or not stratum_name:
            raise TypeError(f"row {index} audit_stratum must be a non-empty string")
        if stratum_name not in strata:
            raise ValueError(f"row {index} audit_stratum is absent from audit report")
        spec = strata[stratum_name]
        if not isinstance(spec, dict):
            raise TypeError(f"audit report stratum {stratum_name!r} must be an object")
        source = row["source"]
        expected = {
            "primary_category": spec.get("primary_category"),
            "source_id": spec.get("source_id"),
            "config": spec.get("config"),
        }
        actual = {
            "primary_category": row.get("primary_category"),
            "source_id": source.get("source_id"),
            "config": source.get("config"),
        }
        if actual != expected:
            raise ValueError(f"row {index} provenance does not match audit stratum")
        row_weight = _weight(row, index)
        if not math.isclose(
            row_weight, float(spec["sampling_weight"]), rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError(f"row {index} sampling weight differs from audit report")
        observed_counts[stratum_name] += 1

    if observed_counts != sampled_counts:
        raise ValueError("observed per-stratum sample counts differ from audit report")
    if audit_report.get("population_documents") != populations:
        raise ValueError("audit report population_documents differs from stratum populations")


def _wilson_interval(rate: float, effective_n: float) -> tuple[float, float]:
    if effective_n <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    z2 = z * z
    denominator = 1.0 + z2 / effective_n
    center = (rate + z2 / (2.0 * effective_n)) / denominator
    half = (
        z
        * math.sqrt(
            rate * (1.0 - rate) / effective_n
            + z2 / (4.0 * effective_n * effective_n)
        )
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def _weighted_binary_summary(
    observations: list[tuple[float, bool]],
    *,
    prior_rate: float,
    prior_strength: float,
) -> dict[str, Any]:
    total_weight = sum(weight for weight, _ in observations)
    positive_weight = sum(weight for weight, positive in observations if positive)
    square_weight_sum = sum(weight * weight for weight, _ in observations)
    effective_n = (
        total_weight * total_weight / square_weight_sum if square_weight_sum else 0.0
    )
    rate = positive_weight / total_weight if total_weight else None
    smoothed = (
        (rate * effective_n + prior_rate * prior_strength)
        / (effective_n + prior_strength)
        if rate is not None
        else None
    )
    lower, upper = (
        _wilson_interval(rate, effective_n)
        if rate is not None
        else (None, None)
    )
    return {
        "records": len(observations),
        "weighted_support": total_weight,
        "positive_weight": positive_weight,
        "observed_rate": rate,
        "effective_sample_size": effective_n,
        "wilson_95_interval": [lower, upper],
        "shrunk_rate": smoothed,
    }


def build_weighted_feedback(
    rows: list[dict[str, Any]],
    audit_report: dict[str, Any],
    *,
    min_labeled_records: int = 20,
    min_effective_sample_size: float = 10.0,
    prior_rate: float = 0.5,
    prior_strength: float = 20.0,
    input_sha256: str | None = None,
) -> dict[str, Any]:
    """Build scheduler-compatible category rates with design weights and shrinkage."""
    if not rows:
        raise ValueError("annotated audit input contains no records")
    if min_labeled_records < 1:
        raise ValueError("min_labeled_records must be positive")
    if (
        not math.isfinite(min_effective_sample_size)
        or min_effective_sample_size <= 0
    ):
        raise ValueError("min_effective_sample_size must be finite and positive")
    if not math.isfinite(prior_rate) or not 0.0 <= prior_rate <= 1.0:
        raise ValueError("prior_rate must be in [0, 1]")
    if not math.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("prior_strength must be finite and non-negative")
    if not math.isclose(prior_rate, 0.5, abs_tol=1e-12):
        raise ValueError(
            "prior_rate must be 0.5 so missing/weak audit evidence stays neutral "
            "for the current dynamic_mixture_scheduler"
        )

    seen_document_ids: set[str] = set()
    for index, row in enumerate(rows, 1):
        _validate_row(row, index)
        document_id = row.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise TypeError(f"row {index} document_id must be a non-empty string")
        if document_id in seen_document_ids:
            raise ValueError(f"duplicate document_id in annotated audit input: {document_id}")
        seen_document_ids.add(document_id)
    _validate_report_binding(rows, audit_report)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["primary_category"]].append(row)

    scheduler_categories: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    rights_by_category: dict[str, dict[str, int]] = {}
    for category in sorted(CATEGORY_LABELS):
        category_rows = grouped.get(category, [])
        all_weight = sum(_weight(row, index) for index, row in enumerate(category_rows, 1))
        quality_observations: list[tuple[float, bool]] = []
        quality_only: list[tuple[float, bool]] = []
        relevance_only: list[tuple[float, bool]] = []
        assignment: list[tuple[float, bool]] = []
        source_statuses: Counter[str] = Counter()

        for index, row in enumerate(category_rows, 1):
            weight = _weight(row, index)
            source_statuses[row["source"]["license_review_status"]] += 1
            quality = row.get("audited_quality")
            relevance = row.get("audited_source_relevance")
            if quality in QUALITY_LABELS:
                quality_only.append((weight, quality in {"high", "medium"}))
            if relevance in RELEVANCE_LABELS:
                relevance_only.append((weight, relevance in {"relevant", "partially_relevant"}))
            if quality in QUALITY_LABELS and relevance in RELEVANCE_LABELS:
                quality_observations.append(
                    (
                        weight,
                        quality in {"high", "medium"}
                        and relevance in {"relevant", "partially_relevant"},
                    )
                )
            audited_category = row.get("audited_category")
            if isinstance(audited_category, str) and audited_category in CATEGORY_LABELS:
                assignment.append((weight, audited_category == category))

        quality_summary = _weighted_binary_summary(
            quality_observations, prior_rate=prior_rate, prior_strength=prior_strength
        )
        quality_count = quality_summary["records"]
        quality_n_eff = quality_summary["effective_sample_size"]
        eligible = (
            quality_count >= min_labeled_records
            and quality_n_eff >= min_effective_sample_size
        )
        if eligible:
            scheduler_categories[category] = {
                "high_or_medium_quality_rate": quality_summary["shrunk_rate"]
            }

        rights_by_category[category] = dict(sorted(source_statuses.items()))
        diagnostics[category] = {
            "sample_records": len(category_rows),
            "sample_population_weight": all_weight,
            "joint_quality_relevance": quality_summary,
            "quality_only_high_or_medium": _weighted_binary_summary(
                quality_only, prior_rate=prior_rate, prior_strength=prior_strength
            ),
            "source_relevance_rate": _weighted_binary_summary(
                relevance_only, prior_rate=prior_rate, prior_strength=prior_strength
            ),
            "category_assignment_accuracy": _weighted_binary_summary(
                assignment, prior_rate=prior_rate, prior_strength=prior_strength
            ),
            "joint_annotation_coverage": (
                quality_summary["weighted_support"] / all_weight if all_weight else 0.0
            ),
            "scheduler_feedback_eligible": eligible,
            "license_review_status_sample_counts": dict(sorted(source_statuses.items())),
        }

    return {
        "schema_version": FEEDBACK_SCHEMA,
        "status": "candidate_weighted_quality_feedback_not_training_approval",
        "method": (
            "stratum_population_over_sample_weighted_joint_rate_of_high_or_medium_quality "
            "and relevant_or_partially_relevant_content; Kish effective sample size; "
            "Wilson 95% interval; shrinkage toward neutral rate 0.5"
        ),
        "categories": scheduler_categories,
        "diagnostics": diagnostics,
        "parameters": {
            "min_labeled_records": min_labeled_records,
            "min_effective_sample_size": min_effective_sample_size,
            "prior_rate": prior_rate,
            "prior_strength_effective_records": prior_strength,
            "feedback_rate_field": "high_or_medium_quality_rate",
            "neutral_value_for_current_scheduler": 0.5,
        },
        "sample": {
            "records": len(rows),
            "source_population_documents": audit_report["population_documents"],
            "source_run_id": audit_report.get("source_provenance", {}).get("workflow_run_id"),
            "source_artifact_id": audit_report.get("source_provenance", {}).get("artifact_id"),
            "source_artifact_digest": audit_report.get("source_provenance", {}).get("artifact_digest"),
            "annotated_jsonl_sha256": input_sha256,
            "audit_seed": audit_report.get("seed"),
            "strata": len(audit_report["strata"]),
        },
        "source_rights": {
            "status": "tracked_separately_from_content_quality",
            "license_review_status_sample_counts": dict(sorted(
                Counter(
                    status
                    for counts in rights_by_category.values()
                    for status, count in counts.items()
                    for _ in range(count)
                ).items()
            )),
        },
        "policy": {
            "training_approval": False,
            "source_rights_approval": False,
            "unlabeled_and_uncertain_values": "excluded_from_rate_denominators",
            "scheduler_input": "categories.<category>.high_or_medium_quality_rate",
            "low_effective_sample_size": "omit feedback field so dynamic scheduler treats it as neutral",
        },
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
    parser.add_argument("--input", type=Path, required=True, help="Merged annotated JSONL")
    parser.add_argument("--audit-report", type=Path, required=True, help="Matching human-audit-report.json")
    parser.add_argument("--output", type=Path, required=True, help="Scheduler-compatible feedback JSON")
    parser.add_argument("--min-labeled-records", type=int, default=20)
    parser.add_argument("--min-effective-sample-size", type=float, default=10.0)
    parser.add_argument("--prior-strength", type=float, default=20.0)
    args = parser.parse_args()
    rows = load_rows(args.input)
    audit_report = json.loads(args.audit_report.read_text(encoding="utf-8"))
    result = build_weighted_feedback(
        rows,
        audit_report,
        min_labeled_records=args.min_labeled_records,
        min_effective_sample_size=args.min_effective_sample_size,
        prior_strength=args.prior_strength,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "eligible_categories": sorted(result["categories"]),
        "sample_records": result["sample"]["records"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
