import hashlib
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



def test_acquired_mixture_sampler_deduplicates_like_expansion_audit(tmp_path: Path) -> None:
    prior = tmp_path / "prior" / "raw"
    expansion = tmp_path / "expansion"
    prior.mkdir(parents=True)
    expansion.mkdir()
    zh_row = {
        "text": "Café   shared document",
        "document_id": "zh-prior",
        "primary_category": "zh-general",
        "source": {"source_id": "wikimedia/wikipedia", "config": "20231101.zh",
                   "license_review_status": "pending"},
    }
    duplicate_zh = {
        **zh_row,
        "text": "Cafe\u0301 shared document",
        "document_id": "zh-expansion",
    }
    duplicate_code = {
        "text": "Café shared document",
        "document_id": "code-duplicate",
        "primary_category": "code",
        "source": {"source_id": "allenai/dolma3.5_pool", "config": "swallow-code",
                   "license_review_status": "pending"},
    }
    unique_en = {
        "text": "A separate English document",
        "document_id": "en-unique",
        "primary_category": "en-general",
        "source": {"source_id": "allenai/dolma3.5_pool", "config": "cc_all_dressed",
                   "license_review_status": "pending"},
    }
    (prior / "zh-general.jsonl").write_text(
        json.dumps(zh_row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (expansion / "zh-general-extra.jsonl").write_text(
        json.dumps(duplicate_zh, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (expansion / "code-extra.jsonl").write_text(
        json.dumps(duplicate_code, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (expansion / "unspecified-extra.jsonl").write_text(
        json.dumps({
            "text": "Unclassified control row",
            "primary_category": "unspecified",
            "source": {"source_id": "unclassified/source", "config": "unknown"},
        }) + "\n",
        encoding="utf-8",
    )
    (expansion / "en-general-extra.jsonl").write_text(
        json.dumps(unique_en, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_acquired_mixture.py"
    output = tmp_path / "deduped-sample.jsonl"
    report_path = tmp_path / "deduped-report.json"
    subprocess.run([
        sys.executable, str(script), "--input",
        str(expansion / "code-extra.jsonl"),
        str(prior / "zh-general.jsonl"),
        str(expansion / "en-general-extra.jsonl"),
        str(expansion / "zh-general-extra.jsonl"),
        str(expansion / "unspecified-extra.jsonl"),
        "--output", str(output), "--report", str(report_path),
        "--per-stratum", "5", "--seed", "29", "--dedupe-exact",
    ], check=True, capture_output=True, text=True)

    sample = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert len(sample) == 2
    assert {row["primary_category"] for row in sample} == {"zh-general", "en-general"}
    assert report["population_documents"] == 2
    assert report["deduplication"]["enabled"] is True
    assert report["deduplication"]["duplicate_documents_removed"] == 2
    assert report["deduplication"]["cross_category_duplicates_removed"] == 1
    assert report["deduplication"]["out_of_scope_rows_excluded"] == 1
    assert all(row["audit_stratum_population"] == 1 for row in sample)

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


def test_acquired_mixture_sampler_derives_stable_hashes_and_preserves_source_digest(tmp_path: Path) -> None:
    rows = [
        {"text": "missing source digest", "document_id": "missing", "primary_category": "code",
         "source": {"source_id": "dataset/hash", "config": "code"}},
        {"text": "incorrect source digest", "document_id": "incorrect", "content_sha256": "0" * 64,
         "primary_category": "code", "source": {"source_id": "dataset/hash", "config": "code"}},
        {"text": "correct source digest", "document_id": "correct", "primary_category": "code",
         "source": {"source_id": "dataset/hash", "config": "code"}},
    ]
    rows[2]["content_sha256"] = hashlib.sha256(rows[2]["text"].encode("utf-8")).hexdigest()
    source = tmp_path / "hash-shards.jsonl"
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_acquired_mixture.py"
    output = tmp_path / "hash-sample.jsonl"
    report_path = tmp_path / "hash-report.json"
    subprocess.run([
        sys.executable, str(script), "--input", str(source), "--output", str(output),
        "--report", str(report_path), "--per-stratum", "3", "--seed", "29",
    ], check=True, capture_output=True, text=True)
    sample = {
        row["document_id"]: row
        for row in (json.loads(line) for line in output.read_text(encoding="utf-8").splitlines())
    }
    for row in rows:
        sampled = sample[row["document_id"]]
        assert sampled["content_sha256"] == hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
    assert sample["missing"]["content_sha256_origin"] == "derived_from_text_utf8"
    assert sample["incorrect"]["content_sha256_origin"] == "derived_from_text_utf8"
    assert sample["incorrect"]["source_content_sha256"] == "0" * 64
    assert sample["correct"]["content_sha256_origin"] == "source_verified_against_text"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["content_hash_origins"] == {
        "derived_from_text_utf8": 2,
        "source_verified_against_text": 1,
    }
