from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.evaluate_acquired_mixture_audit import evaluate_rows


def test_category_metrics_use_stratum_expansion_weights() -> None:
    rows = [
        {"primary_category": "code", "audited_category": "science-tech", "audit_sampling_weight": 10},
        {"primary_category": "code", "audited_category": "code", "audit_sampling_weight": 10},
        {"primary_category": "math-logic", "audited_category": "math-logic", "audit_sampling_weight": 1},
    ]
    report = evaluate_rows(rows)
    metrics = report["category_classification"]
    assert metrics["evaluated_records"] == 3
    assert metrics["total_population_weight"] == 21
    assert metrics["accuracy"] == 11 / 21
    assert metrics["confusion_matrix"]["weighted_counts"]["science-tech"]["code"] == 10


def test_uncertain_and_unlabeled_annotations_are_reported() -> None:
    rows = [
        {"primary_category": "zh-general", "audited_category": "zh-general",
         "audited_language": "zh", "audit_sampling_weight": 3},
        {"primary_category": "code", "audited_category": "uncertain",
         "audited_language": "uncertain", "audit_notes": "ambiguous sample",
         "audit_sampling_weight": 5},
        {"primary_category": "math-logic", "audited_category": None,
         "audited_language": None, "audit_sampling_weight": 2},
    ]
    report = evaluate_rows(rows)
    metrics = report["category_classification"]
    assert metrics["evaluated_records"] == 1
    assert metrics["population_weighted_coverage"] == 0.3
    assert metrics["excluded_records"] == {"uncertain": 1, "unlabeled": 1}
    language = report["annotation_summaries"]["audited_language"]
    assert language["population_weighted_counts"] == {"zh": 3.0}
    assert language["excluded_records"] == {"uncertain": 1, "unlabeled": 1}


def test_invalid_weights_fail() -> None:
    try:
        evaluate_rows([{"primary_category": "code", "audited_category": "code",
                        "audit_sampling_weight": 0}])
    except ValueError as exc:
        assert "audit_sampling_weight" in str(exc)
    else:
        raise AssertionError("invalid weight should fail")


def test_cli_writes_source_and_annotation_summaries(tmp_path: Path) -> None:
    source = tmp_path / "labeled.jsonl"
    output = tmp_path / "metrics.json"
    source.write_text(json.dumps({
        "primary_category": "science-tech", "audited_category": "science-tech",
        "audited_source_relevance": "relevant", "audited_language": "en",
        "audited_quality": "high", "audit_sampling_weight": 2,
        "source": {"source_id": "src-a", "license_review_status": "pending"},
    }) + "\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_acquired_mixture_audit.py"
    subprocess.run([sys.executable, str(script), "--input", str(source),
                    "--output", str(output)], check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["category_classification"]["accuracy"] == 1.0
    quality = report["annotation_summaries"]["audited_quality"]
    assert quality["population_weighted_counts"] == {"high": 2.0}
    assert report["sources"]["src-a"]["license_review_status_sample_counts"] == {"pending": 1}


def test_invalid_annotation_enums_fail_fast() -> None:
    invalid_rows = [
        {"primary_category": "zh-general", "audited_category": "zh_general"},
        {"primary_category": "zh-general", "audited_language": "Chinese"},
        {"primary_category": "zh-general", "audited_quality": "great"},
        {"primary_category": "unknown-domain", "audited_category": "zh-general"},
    ]
    for row in invalid_rows:
        try:
            evaluate_rows([row])
        except ValueError as exc:
            assert "invalid" in str(exc)
        else:
            raise AssertionError(f"invalid label was accepted: {row}")


def test_all_documented_annotation_enums_are_accepted() -> None:
    row = {
        "primary_category": "other-languages",
        "audited_category": "education-tutorials",
        "audited_source_relevance": "partially_relevant",
        "audited_language": "mixed",
        "audited_quality": "unusable",
    }
    report = evaluate_rows([row])
    assert report["category_classification"]["accuracy"] == 0.0


def test_uncertain_requires_audit_notes() -> None:
    row = {"primary_category": "zh-general", "audited_category": "uncertain"}
    try:
        evaluate_rows([row])
    except ValueError as exc:
        assert "audit_notes" in str(exc)
    else:
        raise AssertionError("uncertain annotation without notes should fail")


def test_boolean_and_non_numeric_weights_fail() -> None:
    for weight in (True, "2", None):
        try:
            evaluate_rows([{
                "primary_category": "code",
                "audited_category": "code",
                "audit_sampling_weight": weight,
            }])
        except ValueError as exc:
            assert "audit_sampling_weight" in str(exc)
        else:
            raise AssertionError(f"invalid weight accepted: {weight!r}")


def test_non_object_rows_fail() -> None:
    try:
        evaluate_rows([["not", "an", "object"]])
    except TypeError as exc:
        assert "JSON object" in str(exc)
    else:
        raise AssertionError("non-object row should fail")
