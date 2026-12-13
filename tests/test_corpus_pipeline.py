import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scripts import audit_corpus, filter_split_corpus


def test_corpus_filter_near_dedup_quality_and_stable_splits(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    output = tmp_path / "out"
    original = "A sufficiently long document describing language model training, tokenizer design, and evaluation procedures."
    near_copy = "A sufficiently long document describing language model training, tokenizer design, and evaluation procedure!"
    exact_copy = original
    unique = "A completely different document describing astronomy observations, telescope calibration, and stellar classification."
    rows = [original, near_copy, exact_copy, unique]
    source.write_text("".join(json.dumps({"text": value}) + "\n" for value in rows), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output),
         "--min-chars", "10", "--near-duplicate-distance", "7",
         "--dataset-id", "test-corpus", "--dataset-version", "v1"],
        check=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["duplicates_exact"] == 1
    assert manifest["counts"]["duplicates_near"] == 1
    assert sum(manifest["counts"].get(key, 0) for key in ("train", "validation", "test")) == 2
    assert manifest["quality_scoring"]["mean_score"] > 0
    assert manifest["format_version"] == 3
    assert manifest["dataset"] == {"id": "test-corpus", "version": "v1"}
    for split in ("train", "validation", "test"):
        split_path = output / f"{split}.jsonl"
        expected = hashlib.sha256(split_path.read_bytes()).hexdigest()
        assert manifest["outputs"][f"{split}.jsonl"]["sha256"] == expected

    emitted = []
    for split in ("train", "validation", "test"):
        path = output / f"{split}.jsonl"
        emitted.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    assert len(emitted) == 2
    assert all("quality" in row and 0 <= row["quality"]["score"] <= 100 for row in emitted)
    assert all(row["split"] in {"train", "validation", "test"} for row in emitted)



def test_corpus_filter_records_provenance_and_heuristic_labels(tmp_path: Path) -> None:
    source = tmp_path / "mixed-source.jsonl"
    output = tmp_path / "out"
    metadata = tmp_path / "sources.json"
    rows = [
        {"text": "这是一个关于天文学实验和物理研究的中文科学文档，包含观测结果和研究假设。"},
        {"text": "def calculate(value):\n    return value + 1\n\nclass Calculator: pass"},
        {"text": "This English document discusses astronomy observations and physics experiments in detail."},
    ]
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    metadata.write_text(json.dumps({
        source.name: {
            "source_id": "fixture-source-01",
            "source_url": "https://example.invalid/dataset",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "terms_url": "https://example.invalid/terms",
            "attribution": "Fixture dataset",
            "collected_at": "2026-12-10",
            "license_review_status": "verified",
            "reviewed_by": "test-fixture",
        }
    }), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output),
         "--source-metadata", str(metadata), "--min-chars", "10", "--near-duplicate-distance", "0"],
        check=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["registered_sources"] == 1
    assert manifest["provenance"]["declared_verified_license_sources"] == 1
    assert manifest["classification"]["language_counts"]["zh"] >= 1
    assert manifest["classification"]["language_counts"]["en"] >= 1
    assert manifest["classification"]["domain_counts"]["code"] >= 1
    assert "content_flag_counts" in manifest["classification"]

    emitted = []
    for split in ("train", "validation", "test"):
        emitted.extend(json.loads(line) for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
    assert len(emitted) == 3
    assert all(row["source"]["source_id"] == "fixture-source-01" for row in emitted)
    assert all(row["classification"]["method"] == "unicode-script-and-high-precision-keyword-heuristic" for row in emitted)


def test_domain_classifier_does_not_treat_generic_equals_as_math() -> None:
    science = filter_split_corpus.classify_text(
        "The experiment and hypothesis explain the physics result = baseline."
    )
    math = filter_split_corpus.classify_text(
        "The proof derives an equation and theorem from the stated assumptions."
    )
    assert science["domain"] == "science"
    assert math["domain"] == "math"


def test_filter_preserves_row_level_source_identity_in_mixed_shard(tmp_path: Path) -> None:
    source = tmp_path / "mixed-shard.jsonl"
    output = tmp_path / "mixed-out"
    metadata = tmp_path / "sources.json"
    rows = [
        {
            "text": "A unique document from source alpha describing astronomy and observational science.",
            "source": {"source_id": "source-alpha", "source_url": "https://alpha.invalid/data",
                       "declared_license": "MIT", "dataset_revision": "alpha-r1", "config": "alpha"},
        },
        {
            "text": "A different unique document from source beta describing numerical analysis methods.",
            "source": {"source_id": "source-beta", "source_url": "https://beta.invalid/data",
                       "declared_license": "CC-BY-4.0", "dataset_revision": "beta-r2", "config": "beta"},
        },
    ]
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    metadata.write_text(json.dumps({
        source.name: {
            "source_id": "source-alpha",
            "source_url": "https://alpha.invalid/data",
            "license": "MIT",
            "license_review_status": "verified",
            "reviewed_by": "fixture-reviewer",
        }
    }), encoding="utf-8")
    review_register = tmp_path / "source-review-register.json"
    review_register.write_text(json.dumps({
        "source-alpha": {
            "source_id": "source-alpha",
            "source_url": "https://alpha.invalid/data",
            "license": "MIT",
            "license_url": "https://opensource.org/license/mit/",
            "terms_url": "https://alpha.invalid/terms",
            "attribution": "Alpha attribution",
            "collected_at": "2026-12-10",
            "license_review_status": "verified",
            "reviewed_by": "fixture-reviewer",
            "dataset_revision": "alpha-r1",
            "configs": ["alpha"],
        },
        "source-beta": {
            "source_id": "source-beta",
            "source_url": "https://beta.invalid/data",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "terms_url": "https://beta.invalid/terms",
            "collected_at": "2026-12-10",
            "license_review_status": "pending",
            "reviewed_by": None,
            "dataset_revision": "beta-r2",
            "configs": ["beta"],
        },
    }), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output),
         "--source-metadata", str(metadata), "--source-review-register", str(review_register),
         "--min-chars", "10", "--near-duplicate-distance", "0"],
        check=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    emitted = []
    for split in ("train", "validation", "test"):
        emitted.extend(json.loads(line) for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
    by_source = {row["source"]["source_id"]: row["source"] for row in emitted}
    assert set(by_source) == {"source-alpha", "source-beta"}
    assert by_source["source-alpha"]["license"] == "MIT"
    assert by_source["source-alpha"]["license_review_status"] == "verified"
    assert by_source["source-beta"]["license"] == "CC-BY-4.0"
    assert by_source["source-beta"]["license_review_status"] == "pending"
    assert manifest["provenance"]["registered_sources"] == 2
    assert manifest["provenance"]["declared_verified_license_sources"] == 1
    assert len(manifest["provenance"]["sources"]) == 2


def _legacy_simhash64(text: str, ngram_size: int = 3) -> int:
    import re

    compact = re.sub(r"\s+", " ", text)
    features = [compact] if len(compact) < ngram_size else [
        compact[index:index + ngram_size]
        for index in range(len(compact) - ngram_size + 1)
    ]
    votes = [0] * 64
    for feature in features:
        value = int.from_bytes(
            hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(64):
            votes[bit] += 1 if value & (1 << bit) else -1
    return sum(1 << bit for bit, vote in enumerate(votes) if vote >= 0)


def test_bit_sliced_simhash_matches_legacy_fingerprint() -> None:
    samples = [
        "",
        "a",
        "ab",
        "abc",
        "abc" * 200,
        "中文字符与English混合文本。" * 40,
        "repeated words repeated words repeated words " * 80,
        "line one\nline two\tline three",
        "line one   line two\t\tline three",
    ]
    for sample in samples:
        assert filter_split_corpus.simhash64(sample) == _legacy_simhash64(sample)



def test_near_duplicate_index_merges_sorted_buckets_without_duplicate_candidates() -> None:
    index = filter_split_corpus.NearDuplicateIndex(max_distance=3)
    fingerprints = [0, 1 << 63, 0b101, 0b1111, (1 << 32) | 0b101]
    for fingerprint in fingerprints:
        index.add(fingerprint)

    assert index.find_match(0b111) == 0
    assert index.find_match((1 << 32) | 0b111) == 2
    assert index.find_match((1 << 16) | (1 << 32) | (1 << 48) | 0b110) is None


def test_adaptive_lsh_shares_a_band_for_all_pairs_within_threshold() -> None:
    import random

    rng = random.Random(1729)
    for threshold in range(8):
        index = filter_split_corpus.NearDuplicateIndex(max_distance=threshold)
        for _ in range(128):
            original = rng.getrandbits(64)
            distance = rng.randrange(threshold + 1)
            mutated = original
            for bit in rng.sample(range(64), distance):
                mutated ^= 1 << bit
            original_keys = set(index._band_keys(original))
            mutated_keys = set(index._band_keys(mutated))
            assert original_keys & mutated_keys
            assert filter_split_corpus.hamming_distance(original, mutated) <= threshold


def test_audit_sampler_is_streaming_deterministic_and_stratified(tmp_path: Path) -> None:
    source = tmp_path / "audit-input.jsonl"
    rows = []
    for index in range(40):
        language = "zh" if index % 2 == 0 else "en"
        domain = "math" if index % 4 < 2 else "science"
        rows.append({
            "text": f"document-{index}",
            "split": "train",
            "source": {"source_id": "fixture"},
            "classification": {"language": language, "domain": domain},
        })
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    first, first_report, population = audit_corpus.stratified_sample([source], 3, 17)
    second, second_report, second_population = audit_corpus.stratified_sample([source], 3, 17)

    assert population == second_population == 40
    assert first_report == second_report
    assert first == second
    assert len(first) == 12
    assert all(item["audited_language"] is None for item in first)
    assert all(item["predicted_content_flags"] == [] for item in first)
    assert all(item["input_file"] == str(source) for item in first)
    assert sum(item["population"] for item in first_report.values()) == 40
    assert all(item["sampled"] == 3 for item in first_report.values())



def test_filter_emits_machine_readable_progress(tmp_path: Path) -> None:
    source = tmp_path / "progress-input.jsonl"
    output = tmp_path / "progress-out"
    rows = [
        {"text": f"Progress fixture document number {index} contains enough unique words for filtering."}
        for index in range(3)
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    result = subprocess.run(
        [
            sys.executable, str(script), "--input", str(source),
            "--output-dir", str(output), "--min-chars", "10",
            "--near-duplicate-distance", "0", "--progress-interval", "1",
        ],
        check=True, capture_output=True, text=True,
    )
    progress = [
        json.loads(line) for line in result.stdout.splitlines()
        if '"event": "curation_progress"' in line
    ]
    assert len(progress) == 3
    assert progress[-1]["processed_input_documents"] == 3
    assert progress[-1]["documents_per_second"] > 0
    assert progress[-1]["elapsed_seconds"] >= 0



def test_domain_classifier_uses_high_precision_code_markers_and_content_flags() -> None:
    golden_ratio = filter_split_corpus.classify_text(
        "黄金比例是数学常数，也是无理数。它在几何和代数中有应用。"
    )
    topology = filter_split_corpus.classify_text(
        "有向图的拓扑排序是一种算法，涉及图论和复杂度分析。"
    )
    hydrogen = filter_split_corpus.classify_text(
        "氢是一种化学元素，氢原子是宇宙中常见的原子。"
    )
    maps = filter_split_corpus.classify_text(
        "百度地图是一项电子地图服务，用户可以查询街道和建筑物。"
    )
    adult = filter_split_corpus.classify_text(
        "日本AV女优的成人DVD作品与成人影片发行信息。"
    )
    code = filter_split_corpus.classify_text(
        "def calculate(value):\n    return value + 1\n\nclass Calculator:\n    pass"
    )

    assert golden_ratio["domain"] == "math"
    assert topology["domain"] == "math"
    assert hydrogen["domain"] == "science"
    assert maps["domain"] == "general"
    assert "adult_industry" in adult["content_flags"]
    assert code["domain"] == "code"


def test_filter_keeps_source_pending_when_review_register_revision_or_config_mismatches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "review-mismatch.jsonl"
    output = tmp_path / "review-mismatch-out"
    review_register = tmp_path / "source-review-register.json"
    row = {
        "text": "A sufficiently long, unique document describing astronomy and observational science.",
        "source": {
            "source_id": "source-gamma",
            "source_url": "https://gamma.invalid/data",
            "declared_license": "MIT",
            "dataset_revision": "wrong-revision",
            "config": "wrong-config",
        },
    }
    source.write_text(json.dumps(row) + "\\n", encoding="utf-8")
    review_register.write_text(json.dumps({
        "source-gamma": {
            "source_id": "source-gamma",
            "source_url": "https://gamma.invalid/data",
            "license": "MIT",
            "license_url": "https://opensource.org/license/mit/",
            "terms_url": "https://gamma.invalid/terms",
            "collected_at": "2026-12-10",
            "license_review_status": "verified",
            "reviewed_by": "fixture-reviewer",
            "dataset_revision": "expected-revision",
            "configs": ["expected-config"],
        }
    }), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "filter_split_corpus.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output-dir", str(output),
         "--source-review-register", str(review_register), "--min-chars", "10",
         "--near-duplicate-distance", "0"],
        check=True,
    )
    emitted = []
    for split in ("train", "validation", "test"):
        emitted.extend(
            json.loads(line)
            for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        )
    assert len(emitted) == 1
    assert emitted[0]["source"]["license_review_status"] == "pending"
    assert emitted[0]["source"]["reviewed_by"] is None
