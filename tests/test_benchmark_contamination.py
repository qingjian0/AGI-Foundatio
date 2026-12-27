import json
import subprocess
import sys
from pathlib import Path


def _run(tmp_path: Path, corpus_rows: list[dict], benchmark_rows: list[dict], *extra: str) -> dict:
    corpus = tmp_path / "corpus.jsonl"
    benchmark = tmp_path / "benchmark.jsonl"
    report = tmp_path / "report.json"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in corpus_rows), encoding="utf-8")
    benchmark.write_text("".join(json.dumps(row) + "\n" for row in benchmark_rows), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_benchmark_contamination.py"
    subprocess.run(
        [sys.executable, str(script), "--corpus", str(corpus), "--benchmarks", str(benchmark),
         "--output", str(report), *extra],
        check=True,
    )
    return json.loads(report.read_text(encoding="utf-8"))


def test_benchmark_contamination_screen_flags_exact_and_same_document_overlap(tmp_path: Path) -> None:
    corpus_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    near_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda nu"
    result = _run(
        tmp_path,
        [{"text": corpus_text}],
        [{"question": corpus_text}, {"question": near_text}],
        "--overlap-threshold", "0.7",
    )
    assert result["benchmark_documents"] == 2
    assert result["flagged_documents"] == 2
    assert result["findings"][0]["exact_match"] is True
    assert result["findings"][1]["exact_match"] is False
    assert result["findings"][1]["shingle_overlap"] >= 0.7
    assert result["findings"][1]["best_corpus_line"] == 1


def test_benchmark_contamination_exact_only_skips_shingles(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        [{"text": "Exact phrase with stable words"}],
        [{"question": "Exact phrase with stable words"},
         {"question": "A distinct benchmark question"}],
        "--exact-only",
    )
    assert result["exact_only"] if "exact_only" in result else result["method"].endswith("only")
    assert result["benchmark_documents"] == 2
    assert result["flagged_documents"] == 1
    assert result["findings"][0]["exact_match"] is True


def test_shingles_from_separate_documents_do_not_accumulate(tmp_path: Path) -> None:
    query = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    # Each document shares only 3/5 query shingles. Their union covers all
    # query shingles, but neither document individually reaches the 0.8 gate.
    result = _run(
        tmp_path,
        [
            {"text": "alpha beta gamma delta epsilon zeta eta theta iota kappa"},
            {"text": "gamma delta epsilon zeta eta theta iota kappa lambda mu"},
        ],
        [{"question": query}],
        "--overlap-threshold", "0.8",
    )
    assert result["flagged_documents"] == 0
