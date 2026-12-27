import json
import subprocess
import sys
from pathlib import Path

from scripts.collect_hf_corpus import build_record
from scripts.stratify_bilingual_corpus import classify_language, classify_record_language, rank


def test_language_classifier_and_stable_rank() -> None:
    assert classify_language("这是一个中文句子，用于测试。") == "zh"
    assert classify_language("This is an English sentence for testing.") == "en"
    row = {"id": "x", "text": "sample"}
    assert rank(row, 17) == rank(row, 17)
    assert rank(row, 17) != rank(row, 18)


def test_source_language_metadata_precedes_text_heuristic() -> None:
    language, heuristic, method = classify_record_language(
        {"text": "This English-looking sample has a zh source label.", "source_language": "zh"}
    )
    assert language == "zh"
    assert heuristic == "en"
    assert method == "source-metadata"


def test_collector_preserves_document_provenance() -> None:
    record = build_record(
        {"id": "wiki-123", "url": "https://example.org/article",
         "title": "Example title", "language": "en", "text": " body "},
        " body ", dataset="example/data", revision="deadbeef", config="en",
        split="train", language_filter="all", language_field=None,
        source_language="zh", collected_at="2026-12-10T00:00:00+00:00",
    )
    assert record["text"] == "body"
    assert record["document_id"] == "wiki-123"
    assert record["document_url"] == "https://example.org/article"
    assert record["title"] == "Example title"
    assert record["source_language"] == "en"
    assert record["source"]["dataset_revision"] == "deadbeef"
    assert record["source"]["license_review_status"] == "pending"


def test_collector_uses_config_language_when_row_has_no_language() -> None:
    record = build_record(
        {"id": "13", "url": "https://zh.wikipedia.org/wiki/example",
         "title": "中文条目", "text": "中文正文"},
        "中文正文", dataset="wikimedia/wikipedia", revision="deadbeef",
        config="20231101.zh", split="train", language_filter="all",
        language_field=None, source_language="zh",
        collected_at="2026-12-10T00:00:00+00:00",
    )
    assert record["source_language"] == "zh"


def test_collector_handles_missing_optional_provenance() -> None:
    record = build_record(
        {"text": "English text", "language": "en"}, "English text",
        dataset="example/data", revision="deadbeef", config=None, split="train",
        language_filter="all", language_field="language", source_language=None,
        collected_at="2026-12-10T00:00:00+00:00",
    )
    assert record["document_id"] == record["content_sha256"]
    assert record["source_record_id"] is None
    assert record["document_url"] is None
    assert record["title"] is None
    assert record["source_language"] == "en"


def _run_splitter(source: Path, output: Path, *extra: str) -> subprocess.CompletedProcess:
    script = Path(__file__).resolve().parents[1] / "scripts" / "stratify_bilingual_corpus.py"
    return subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output), *extra],
        check=False, capture_output=True, text=True,
    )


def test_bilingual_splits_are_balanced_and_deterministic(tmp_path) -> None:
    source = tmp_path / "input.jsonl"
    rows = ([{"text": f"这是第{i}条中文样本内容。"} for i in range(20)]
            + [{"text": f"This is English sample number {i} with enough words."} for i in range(20)])
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    output = tmp_path / "out"
    result = _run_splitter(source, output, "--max-docs-per-language", "10", "--seed", "9")
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "bilingual-manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_counts"] == {"zh": 10, "en": 10}
    assert manifest["split_language_counts"] == {
        "train": {"en": 8, "zh": 8}, "validation": {"en": 1, "zh": 1},
        "test": {"en": 1, "zh": 1}}
    second = tmp_path / "second"
    result = _run_splitter(source, second, "--max-docs-per-language", "10", "--seed", "9")
    assert result.returncode == 0, result.stderr
    assert (output / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()


def test_non_fifty_fifty_quota_respects_available_language_counts(tmp_path) -> None:
    source = tmp_path / "imbalanced.jsonl"
    rows = ([{"text": f"中文内容样本 {i}"} for i in range(30)]
            + [{"text": f"English sample content {i}"} for i in range(100)])
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    output = tmp_path / "out"
    result = _run_splitter(source, output, "--max-docs-per-language", "50", "--zh-ratio", "0.7")
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "bilingual-manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_counts"] == {"zh": 30, "en": 13}
    assert max(manifest["selected_counts"].values()) <= 50
    assert manifest["actual_language_ratio_zh"] == 30 / 43


def test_splitter_uses_source_language_metadata_and_reports_disagreement(tmp_path) -> None:
    source = tmp_path / "metadata-labeled.jsonl"
    rows = (
        [{"text": f"English-looking sample {i} for zh source.", "source_language": "zh"}
         for i in range(6)]
        + [{"text": f"这是标记为英文来源的样本 {i}。", "source_language": "en"}
           for i in range(6)]
    )
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    output = tmp_path / "metadata-out"
    result = _run_splitter(source, output, "--max-docs-per-language", "6")
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "bilingual-manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_counts"] == {"zh": 6, "en": 6}
    assert manifest["source_metadata_language_counts"] == {"zh": 6, "en": 6}
    assert manifest["source_metadata_heuristic_disagreements"] == {"zh->en": 6, "en->zh": 6}


def test_bilingual_split_requires_both_languages(tmp_path) -> None:
    source = tmp_path / "zh.jsonl"
    source.write_text(json.dumps({"text": "只有中文文本样本。"}, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    result = _run_splitter(source, tmp_path / "out")
    assert result.returncode != 0
    assert "both zh and en" in result.stderr


def test_collector_dry_run_needs_no_network(tmp_path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "collect_hf_corpus.py"
    result = subprocess.run([
        sys.executable, str(script), "--dataset", "example/dataset", "--revision", "abc123",
        "--source-language", "zh", "--output", str(tmp_path / "sample.jsonl"), "--dry-run",
    ], check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["revision"] == "abc123"
    assert payload["source_language"] == "zh"
    assert not (tmp_path / "sample.jsonl").exists()


def test_collector_requires_language_field_for_filtering(tmp_path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "collect_hf_corpus.py"
    result = subprocess.run([
        sys.executable, str(script), "--dataset", "example/dataset", "--revision", "abc123",
        "--language", "zh", "--output", str(tmp_path / "sample.jsonl"), "--dry-run",
    ], check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert "--language-field" in result.stderr
