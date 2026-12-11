import json
from pathlib import Path

from scripts.evaluate_corpus_labels import classification_metrics, score_field


def test_confusion_matrix_and_per_class_metrics() -> None:
    result = classification_metrics([
        ("zh", "zh"), ("zh", "en"), ("en", "en"), ("en", "en"),
    ])
    assert result["accuracy"] == 0.75
    assert result["per_class"]["zh"]["precision"] == 1.0
    assert result["per_class"]["zh"]["recall"] == 0.5
    assert result["per_class"]["en"]["precision"] == 2 / 3
    assert result["per_class"]["en"]["recall"] == 1.0
    assert result["confusion_matrix"]["weighted_counts"]["zh"]["en"] == 1


def test_stratum_expansion_weights_correct_sample_imbalance() -> None:
    rows = [
        {"predicted_language": "zh", "audited_language": "zh", "audit_sampling_weight": 10},
        {"predicted_language": "zh", "audited_language": "en", "audit_sampling_weight": 10},
        {"predicted_language": "en", "audited_language": "en", "audit_sampling_weight": 1},
    ]
    result = score_field(rows, "language")
    assert result["accuracy"] == 2 / 3
    assert result["population_weighted"]["accuracy"] == 11 / 21
    assert result["total_expansion_weight"] == 21
    assert result["weighted_coverage"] == 1.0


def test_uncertain_and_unlabeled_records_are_reported_not_scored() -> None:
    rows = [
        {"predicted_language": "zh", "audited_language": "zh"},
        {"predicted_language": "en", "audited_language": "uncertain"},
        {"predicted_language": "en", "audited_language": None},
        {"predicted_language": None, "audited_language": "en"},
    ]
    result = score_field(rows, "language")
    assert result["evaluated"] == 1
    assert result["excluded"] == 3
    assert result["coverage"] == 0.25
    assert result["weighted_coverage"] == 0.25
    assert result["excluded_by_reason"] == {
        "missing_prediction": 1, "uncertain": 1, "unlabeled": 1
    }


def test_cli_writes_language_and_domain_report(tmp_path: Path) -> None:
    import subprocess
    import sys

    source = tmp_path / "labeled.jsonl"
    output = tmp_path / "metrics.json"
    source.write_text(json.dumps({
        "predicted_language": "zh", "audited_language": "zh",
        "predicted_domain": "code", "audited_domain": "general",
    }) + "\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_corpus_labels.py"
    subprocess.run([sys.executable, str(script), "--input", str(source),
                    "--output", str(output)], check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["language"]["accuracy"] == 1.0
    assert report["domain"]["accuracy"] == 0.0
    assert report["language"]["population_weighted"]["accuracy"] == 1.0
