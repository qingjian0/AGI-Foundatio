import json
import subprocess
import sys
from pathlib import Path


def test_acquired_mixture_sampler_uses_category_source_and_config_strata(tmp_path: Path) -> None:
    source = tmp_path / "shards.jsonl"
    rows = []
    for i in range(7):
        rows.append({
            "text": f"math document {i}",
            "document_id": f"m{i}",
            "content_sha256": f"hash-m{i}",
            "primary_category": "math-logic",
            "source": {"source_id": "dataset/a", "config": "proofs",
                       "dataset_revision": "abc123", "license_review_status": "pending"},
        })
    for i in range(4):
        rows.append({
            "text": f"math document other config {i}",
            "document_id": f"o{i}",
            "content_sha256": f"hash-o{i}",
            "primary_category": "math-logic",
            "source": {"source_id": "dataset/a", "config": "word-problems",
                       "dataset_revision": "abc123", "license_review_status": "pending"},
        })
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_acquired_mixture.py"
    outputs = [tmp_path / "sample-a.jsonl", tmp_path / "sample-b.jsonl"]
    reports = [tmp_path / "report-a.json", tmp_path / "report-b.json"]
    for output, report in zip(outputs, reports):
        subprocess.run([
            sys.executable, str(script), "--input", str(source), "--output", str(output),
            "--report", str(report), "--per-stratum", "3", "--seed", "29",
        ], check=True, capture_output=True, text=True)

    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    sample = [json.loads(line) for line in outputs[0].read_text(encoding="utf-8").splitlines()]
    assert len(sample) == 6
    assert {row["audited_category"] for row in sample} == {None}
    assert {row["audited_source_relevance"] for row in sample} == {None}
    assert {row["audit_stratum_sampled"] for row in sample} == {3}
    assert {row["audit_sampling_weight"] for row in sample} == {7 / 3, 4 / 3}
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["population_documents"] == 11
    assert report["sample_count"] == 6
    assert len(report["strata"]) == 2
    assert report["status"] == "sample_manifest_only_pending_human_review"
    assert all("sha256" in item for item in report["input_files"].values())


def test_acquired_mixture_sampler_rejects_invalid_rows(tmp_path: Path) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text('{"text": 12}\n', encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_acquired_mixture.py"
    result = subprocess.run([
        sys.executable, str(script), "--input", str(source),
        "--output", str(tmp_path / "sample.jsonl"), "--report", str(tmp_path / "report.json"),
    ], check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert "must be an object with string text" in result.stderr
