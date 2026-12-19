import json
import subprocess
import sys
from pathlib import Path


def test_audit_sampler_is_stratified_deterministic_and_editable(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    rows = [
        {"text": f"中文样本内容 {index}", "classification": {"language": "zh", "domain": "general"},
         "split": "train", "source": {"source_id": "s1"}}
        for index in range(8)
    ] + [
        {"text": f"English code sample {index}", "classification": {"language": "en", "domain": "code"},
         "split": "train", "source": {"source_id": "s2"}}
        for index in range(5)
    ]
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_corpus.py"
    outputs = [tmp_path / "audit-a.jsonl", tmp_path / "audit-b.jsonl"]
    for output in outputs:
        subprocess.run(
            [sys.executable, str(script), "--input", str(source), "--output", str(output),
             "--per-stratum", "2", "--seed", "23"],
            check=True,
        )
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    sampled = [json.loads(line) for line in outputs[0].read_text(encoding="utf-8").splitlines()]
    assert len(sampled) == 4
    assert {row["predicted_language"] for row in sampled} == {"zh", "en"}
    assert all(row["audited_language"] is None and row["audited_domain"] is None for row in sampled)
    assert {row["audit_sampling_weight"] for row in sampled} == {4.0, 2.5}
    assert {row["audit_stratum_population"] for row in sampled} == {8, 5}
    report = json.loads(outputs[0].with_suffix(".report.json").read_text(encoding="utf-8"))
    assert report["population"] == 13
    assert report["sample_count"] == 4
    assert len(report["input_sha256"][str(source)]) == 64
