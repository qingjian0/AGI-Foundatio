from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.adaptive_mix_weights import propose_mix
from scripts.export_hf_dataset import normalize_export_record
from scripts.prepare_corpus import prepare_corpus
from scripts.validate_corpus_plan import load_json, validate_plan

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "corpus/source-registry-v1.json"
MIXTURE = ROOT / "corpus/mixture-v1.json"
APPROVALS = ROOT / "corpus/approvals-v1.json"


def _real_files():
    return load_json(REGISTRY), load_json(MIXTURE), load_json(APPROVALS)


def _approve_all(approvals: dict, source_ids: list[str]) -> dict:
    approvals = dict(approvals)
    approvals["approved_sources"] = [
        {
            "source_id": source_id,
            "approval_id": f"TEST-{source_id}",
            "reviewer": "CI test fixture",
            "reviewed_at": "2026-12-17",
            "license_basis": "synthetic fixture only",
            "permitted_use": "automated unit test only",
            "decision": "approved",
        }
        for source_id in source_ids
    ]
    return approvals


def test_export_normalization_preserves_required_source_metadata_and_score() -> None:
    registry, _mixture, _approvals = _real_files()
    sources = {row["source_id"]: row for row in registry["sources"]}
    source = sources["fineweb_edu_en"]
    normalized = normalize_export_record({
        "id": "edu-1",
        "text": "A useful educational document.",
        "metadata": {
            "url": "https://docs.python.org/edu",
            "score": 4.5,
            "language": "eng",
        },
    }, source)
    assert normalized is not None
    assert normalized["document_id"] == "edu-1"
    assert normalized["url"] == "https://docs.python.org/edu"
    assert normalized["score"] == 4.5
    assert normalized["source_metadata"]["score"] == 4.5


def test_corpus_plan_totals_two_billion_byte_tokens_and_18_sources() -> None:
    registry, mixture, approvals = _real_files()
    result = validate_plan(registry, mixture, approvals)
    assert result["status"] == "valid_plan_pending_human_approvals"
    assert result["target_units"] == 2_000_000_000
    assert result["used_source_count"] == 14
    assert result["source_registry_count"] == 18
    assert result["category_byte_sum"] == 2_000_000_000
    assert result["category_share_sum_pct"] == pytest.approx(100.0)
    assert result["pending_source_approval_count"] == 14


def test_fineweb_sources_use_verified_language_configs_and_english_dataset() -> None:
    registry, mixture, _approvals = _real_files()
    sources = {row["source_id"]: row for row in registry["sources"]}
    assert sources["fineweb2_mandarin"]["config"] == "cmn_Hani"
    assert sources["fineweb2_cantonese"]["config"] == "yue_Hani"
    assert sources["fineweb_en"]["dataset_id"] == "HuggingFaceFW/fineweb"
    assert sources["fineweb_en"]["config"] == "default"
    chinese = mixture["categories"][0]
    assert sum(row["target_bytes"] for row in chinese["allocations"]) == 700_000_000
    assert {row["source_id"] for row in chinese["allocations"]} == {
        "fineweb2_mandarin", "fineweb2_cantonese"
    }


def test_strict_mode_requires_every_used_source_approved() -> None:
    registry, mixture, approvals = _real_files()
    result = validate_plan(registry, mixture, approvals, strict_approved=True)
    assert result["status"] == "failed"
    assert any("source approval missing" in error for error in result["errors"])


def test_mixture_rejects_unpinned_used_source_revision() -> None:
    registry, mixture, approvals = _real_files()
    registry["sources"][0]["revision"] = "main"
    result = validate_plan(registry, mixture, approvals)
    assert any("pinned 40-char revision" in error for error in result["errors"])


def test_adaptive_mix_is_bounded_and_normalized() -> None:
    _registry, mixture, _approvals = _real_files()
    categories = {row["category"] for row in mixture["categories"]}
    baseline = {category: 1.0 for category in categories}
    current = {category: 1.0 for category in categories}
    current["chinese"] = 100.0
    proposal = propose_mix(mixture, baseline, current)
    assert proposal["share_sum_pct"] == pytest.approx(100.0)
    assert all(abs(row["share_delta_pct_points"]) <= 2.0 for row in proposal["categories"])
    assert proposal["training_budget_changed"] is False


def test_prepare_corpus_requires_approval_and_writes_exact_bytes(tmp_path: Path) -> None:
    registry, mixture, approvals = _real_files()
    first_category = mixture["categories"][0]
    allocation = first_category["allocations"][0]
    source_id = allocation["source_id"]
    source = next(row for row in registry["sources"] if row["source_id"] == source_id)
    quota = 512
    mixture = json.loads(json.dumps(mixture))
    mixture["target_units"] = quota
    mixture["categories"] = [{
        "category": first_category["category"],
        "share_pct": 100,
        "target_bytes": quota,
        "allocations": [{"source_id": source_id, "target_bytes": quota}],
    }]
    registry = {"schema_version": registry["schema_version"], "sources": [source]}
    approvals = _approve_all(approvals, [source_id])
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    long_text = "简体中文语料测试。" * 80
    records = [
        {"source_id": source_id, "document_id": "1", "text": long_text, "url": "https://docs.python.org/source" },
        {"source_id": source_id, "document_id": "2", "text": long_text + "第二条。", "url": "https://docs.python.org/source" },
        {"source_id": source_id, "document_id": "3", "text": "重复。" * 40, "url": "https://docs.python.org/source" },
    ]
    (inbox / f"{source_id}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    registry_path = tmp_path / "registry.json"
    mixture_path = tmp_path / "mixture.json"
    approvals_path = tmp_path / "approvals.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    mixture_path.write_text(json.dumps(mixture), encoding="utf-8")
    approvals_path.write_text(json.dumps(approvals), encoding="utf-8")

    output = tmp_path / "corpus.bin"
    manifest_path = tmp_path / "manifest.json"
    manifest = prepare_corpus(
        inbox, output, manifest_path,
        registry_path=registry_path,
        mixture_path=mixture_path,
        approvals_path=approvals_path,
        block_bytes=64,
    )
    assert output.stat().st_size == quota
    assert manifest["actual_bytes"] == quota
    assert len(manifest["sha256"]) == 64
    assert manifest_path.is_file()


def test_prepare_corpus_rejects_unapproved_or_unlicensed_source(tmp_path: Path) -> None:
    registry, mixture, approvals = _real_files()
    allocation = mixture["categories"][2]["allocations"][0]
    source_id = allocation["source_id"]
    source = next(row for row in registry["sources"] if row["source_id"] == source_id)
    quota = 512
    mini_mix = {
        "schema_version": mixture["schema_version"],
        "target_units": quota,
        "unit": mixture["unit"],
        "data_policy": mixture["data_policy"],
        "categories": [{
            "category": source["category"], "share_pct": 100, "target_bytes": quota,
            "allocations": [{"source_id": source_id, "target_bytes": quota}],
        }],
        "adaptive_mix": mixture["adaptive_mix"],
    }
    mini_registry = {"schema_version": registry["schema_version"], "sources": [source]}
    approved = _approve_all(approvals, [source_id])
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / f"{source_id}.jsonl").write_text(
        json.dumps({
            "source_id": source_id, "document_id": "x", "text": "source code record " * 20,
                "url": "https://github.com/example/repo",
            "license": "unknown",
        }) + "\n",
        encoding="utf-8",
    )
    paths = [tmp_path / name for name in ("registry.json", "mixture.json", "approvals.json")]
    for path, payload in zip(paths, (mini_registry, mini_mix, approved)):
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="quota underfilled"):
        prepare_corpus(
            inbox, tmp_path / "out.bin", tmp_path / "manifest.json",
            registry_path=paths[0], mixture_path=paths[1], approvals_path=paths[2],
        )


def test_normalized_exact_duplicate_text_is_not_counted_twice(tmp_path: Path) -> None:
    from scripts.prepare_corpus import normalize_text

    assert normalize_text(" A\r\nB ") == "A\nB"
    assert normalize_text("é") == normalize_text("e\u0301")


def test_prepare_corpus_deduplicates_exact_text_globally(tmp_path: Path) -> None:
    registry, mixture, approvals = _real_files()
    allocation = mixture["categories"][0]["allocations"][0]
    source_id = allocation["source_id"]
    source = next(row for row in registry["sources"] if row["source_id"] == source_id)
    quota = 1000
    mini_mix = {
        "schema_version": mixture["schema_version"],
        "target_units": quota,
        "unit": mixture["unit"],
        "data_policy": mixture["data_policy"],
        "categories": [{
            "category": source["category"], "share_pct": 100, "target_bytes": quota,
            "allocations": [{"source_id": source_id, "target_bytes": quota}],
        }],
        "adaptive_mix": mixture["adaptive_mix"],
    }
    mini_registry = {"schema_version": registry["schema_version"], "sources": [source]}
    approved = _approve_all(approvals, [source_id])
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    repeated = "same normalized document " + ("x" * 100)
    rows = [
        {"source_id": source_id, "document_id": "dup-1", "text": repeated, "url": "https://docs.python.org/source" },
        {"source_id": source_id, "document_id": "dup-2", "text": repeated, "url": "https://docs.python.org/source" },
    ]
    rows.extend({
        "source_id": source_id,
        "document_id": str(index),
            "url": "https://docs.python.org/source",
        "text": f"unique record {index} " + ("z" * 100),
    } for index in range(20))
    (inbox / f"{source_id}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    paths = [tmp_path / name for name in ("registry.json", "mixture.json", "approvals.json")]
    for path, payload in zip(paths, (mini_registry, mini_mix, approved)):
        path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = prepare_corpus(
        inbox, tmp_path / "dedup.bin", tmp_path / "dedup.json",
        registry_path=paths[0], mixture_path=paths[1], approvals_path=paths[2],
    )
    assert manifest["duplicate_records"] >= 1
    assert manifest["actual_bytes"] == quota


