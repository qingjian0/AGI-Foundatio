import json
import subprocess
import sys
from pathlib import Path

from scripts.stratify_bilingual_corpus import classify_language, rank


def test_language_classifier_and_stable_rank() -> None:
    assert classify_language("这是一个中文句子，用于测试。") == "zh"
    assert classify_language("This is an English sentence for testing.") == "en"
    row = {"id": "x", "text": "sample"}
    assert rank(row, 17) == rank(row, 17)
    assert rank(row, 17) != rank(row, 18)


def test_bilingual_splits_are_balanced_and_deterministic(tmp_path) -> None:
    source = tmp_path / "input.jsonl"
    rows = ([{"text": f"这是第{i}条中文样本内容。"} for i in range(20)]
            + [{"text": f"This is English sample number {i} with enough words."} for i in range(20)])
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "stratify_bilingual_corpus.py"
    output = tmp_path / "out"
    subprocess.run([sys.executable, str(script), "--input", str(source), "--output-dir",
                    str(output), "--max-docs-per-language", "10", "--seed", "9"], check=True)
    manifest = json.loads((output / "bilingual-manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_counts"] == {"zh": 10, "en": 10}
    assert manifest["split_language_counts"] == {
        "train": {"en": 8, "zh": 8}, "validation": {"en": 1, "zh": 1},
        "test": {"en": 1, "zh": 1}}
    second = tmp_path / "second"
    subprocess.run([sys.executable, str(script), "--input", str(source), "--output-dir",
                    str(second), "--max-docs-per-language", "10", "--seed", "9"], check=True)
    assert (output / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()


def test_bilingual_split_requires_both_languages(tmp_path) -> None:
    source = tmp_path / "zh.jsonl"
    source.write_text(json.dumps({"text": "只有中文文本样本。"}, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "stratify_bilingual_corpus.py"
    result = subprocess.run([sys.executable, str(script), "--input", str(source),
                             "--output-dir", str(tmp_path / "out")], check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert "both zh and en" in result.stderr


def test_hf_collector_dry_run_needs_no_network(tmp_path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "collect_hf_corpus.py"
    result = subprocess.run([
        sys.executable, str(script), "--dataset", "example/dataset", "--revision", "abc123",
        "--output", str(tmp_path / "sample.jsonl"), "--dry-run",
    ], capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["revision"] == "abc123"
    assert not (tmp_path / "sample.jsonl").exists()
