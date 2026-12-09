import json
import subprocess
import sys
from pathlib import Path


def test_corpus_filter_near_dedup_quality_and_stable_splits(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    output = tmp_path / "out"
    original = "A sufficiently long document describing language model training, tokenizer design, and evaluation procedures."
    near_copy = "A sufficiently long document describing language model training, tokenizer design, and evaluation procedure!"
    exact_copy = original
    unique = "A completely different document describing astronomy observations, telescope calibration, and stellar classification."
    rows = [original, near_copy, exact_copy, unique]
    source.write_text("".join(json.dumps({"text": value}) + "\\n" for value in rows), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output),
         "--min-chars", "10", "--near-duplicate-distance", "7"],
        check=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["duplicates_exact"] == 1
    assert manifest["counts"]["duplicates_near"] == 1
    assert sum(manifest["counts"].get(key, 0) for key in ("train", "validation", "test")) == 2
    assert manifest["quality_scoring"]["mean_score"] > 0

    emitted = []
    for split in ("train", "validation", "test"):
        path = output / f"{split}.jsonl"
        emitted.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    assert len(emitted) == 2
    assert all("quality" in row and 0 <= row["quality"]["score"] <= 100 for row in emitted)
    assert all(row["split"] in {"train", "validation", "test"} for row in emitted)
