import json
import subprocess
import sys
from pathlib import Path


def test_benchmark_contamination_screen_flags_exact_and_overlap(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    report = tmp_path / "report.json"
    corpus_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    near_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda nu"
    corpus.write_text(json.dumps({"text": corpus_text}) + "\n", encoding="utf-8")
    benchmark.write_text(
        "".join(json.dumps({"question": value}) + "\n" for value in (corpus_text, near_text)),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_benchmark_contamination.py"
    subprocess.run(
        [sys.executable, str(script), "--corpus", str(corpus), "--benchmarks", str(benchmark),
         "--output", str(report), "--overlap-threshold", "0.7"],
        check=True,
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["benchmark_documents"] == 2
    assert result["flagged_documents"] >= 1
    assert result["findings"][0]["exact_match"] is True

def test_benchmark_contamination_exact_only_skips_shingles(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    report = tmp_path / "report.json"
    corpus.write_text(json.dumps({"text": "Exact phrase with stable words"}) + "\\n", encoding="utf-8")
    benchmark.write_text(
        json.dumps({"question": "Exact phrase with stable words"}) + "\\n"
        + json.dumps({"question": "A distinct benchmark question"}) + "\\n",
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_benchmark_contamination.py"
    subprocess.run(
        [sys.executable, str(script), "--corpus", str(corpus), "--benchmarks", str(benchmark),
         "--output", str(report), "--exact-only"],
        check=True,
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["exact_only"] is True
    assert result["benchmark_documents"] == 2
    assert result["flagged_documents"] == 1
    assert result["findings"][0]["exact_match"] is True
