from __future__ import annotations

import pytest

from scripts.plan_mixture_rebalance import allocate_integer_quotas, build_report


def test_largest_remainder_allocates_exact_integer_budget_deterministically() -> None:
    weights = {"zh-general": 0.32, "en-general": 0.18, "math-logic": 0.10}
    first = allocate_integer_quotas(weights, 101)
    second = allocate_integer_quotas(dict(reversed(list(weights.items()))), 101)
    assert first == second
    assert sum(first.values()) == 101
    assert first == {"en-general": 30, "math-logic": 17, "zh-general": 54}


def test_planner_accepts_acquisition_audit_schema_and_budget() -> None:
    audit = {
        "actual_tokens": 100,
        "categories": {
            "zh-general": {"target_weight": 0.6, "actual_tokens_with_eos": 20},
            "en-general": {"target_weight": 0.4, "actual_tokens_with_eos": 80},
        },
    }
    report = build_report(audit, training_budget=200)
    assert report["schema_version"].endswith("-v2")
    assert report["target_training_tokens"] == 200
    assert report["sum_of_category_targets"] == 200
    assert report["categories"]["zh-general"]["target_tokens"] == 120
    assert report["categories"]["en-general"]["target_tokens"] == 80
    assert report["declared_actual_matches_category_sum"] is True



def test_planner_accepts_real_expansion_audit_shape() -> None:
    audit = {
        "status": "acquisition_expansion_pending_quality_and_rights_review",
        "target_training_tokens": 2_000_000_000,
        "actual_tokens": 1_207_648_609,
        "categories": {
            "zh-general": {"target_tokens": 640_000_000, "actual_tokens": 79_813_135},
            "en-general": {"target_tokens": 360_000_000, "actual_tokens": 108_544_337},
            "math-logic": {"target_tokens": 200_000_000, "actual_tokens": 531_128_879},
            "code": {"target_tokens": 240_000_000, "actual_tokens": 153_993_689},
            "science-tech": {"target_tokens": 200_000_000, "actual_tokens": 49_143_730},
            "books-encyclopedia": {"target_tokens": 160_000_000, "actual_tokens": 90_232_437},
            "education-tutorials": {"target_tokens": 100_000_000, "actual_tokens": 104_882_957},
            "other-languages": {"target_tokens": 100_000_000, "actual_tokens": 89_909_445},
        },
    }

    report = build_report(audit)

    assert report["target_training_tokens"] == 2_000_000_000
    assert report["current_category_token_total"] == 1_207_648_609
    assert report["declared_actual_matches_category_sum"] is True
    assert report["sum_of_category_targets"] == 2_000_000_000
    assert report["overall_target_coverage"] == 0.6038243
    assert report["additional_tokens_needed_before_downsampling"] == 1_128_363_227
    assert report["existing_tokens_above_category_quotas"] == 336_011_836
    assert report["net_growth_to_target_total"] == 792_351_391
    assert report["categories"]["math-logic"]["tokens_above_quota"] == 331_128_879
    assert report["categories"]["education-tutorials"]["tokens_above_quota"] == 4_882_957
    assert report["categories"]["zh-general"]["additional_tokens_needed"] == 560_186_865
    assert report["categories"]["science-tech"]["additional_tokens_needed"] == 150_856_270

def test_planner_preserves_legacy_explicit_token_targets() -> None:
    report = build_report({"categories": {
        "code": {"target_tokens": 70, "actual_tokens": 50},
        "math-logic": {"target_tokens": 30, "actual_tokens": 40},
    }})
    assert report["categories"]["code"]["additional_tokens_needed"] == 20
    assert report["categories"]["math-logic"]["tokens_above_quota"] == 10


def test_planner_rejects_missing_or_invalid_weights() -> None:
    with pytest.raises(ValueError, match="missing target_weight"):
        build_report({"categories": {
            "code": {"actual_tokens_with_eos": 1, "target_weight": 1.0},
            "math-logic": {"actual_tokens_with_eos": 1},
        }}, training_budget=10)
    with pytest.raises(TypeError, match="target_weight"):
        build_report({"categories": {
            "code": {"actual_tokens_with_eos": 1, "target_weight": True},
        }}, training_budget=10)



def test_planner_rejects_non_integer_actual_token_counts_with_type_error() -> None:
    with pytest.raises(TypeError, match="integer actual_tokens"):
        build_report({"categories": {"code": {"actual_tokens": 1.5, "target_tokens": 10}}})


def test_planner_raises_type_error_for_non_integer_counts_and_seed(tmp_path) -> None:
    from scripts.plan_mixture_rebalance import select_documents

    with pytest.raises(TypeError, match="integer actual_tokens"):
        build_report({
            "categories": {
                "code": {"actual_tokens": "12", "target_tokens": 20},
            },
        })

    with pytest.raises(TypeError, match="seed must be an integer"):
        select_documents(tmp_path / "not-read.jsonl", {"code": 10}, "17")


def test_planner_distinguishes_budget_type_and_value_errors() -> None:
    audit = {
        "categories": {
            "code": {"actual_tokens": 1, "target_tokens": 10},
        },
    }
    with pytest.raises(TypeError, match="target_training_tokens must be an integer"):
        build_report(audit, training_budget=10.5)
    with pytest.raises(ValueError, match="target_training_tokens must be a positive integer"):
        build_report(audit, training_budget=0)

def test_integer_quota_allocator_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        allocate_integer_quotas({"code": 1.0}, 0)
    with pytest.raises(ValueError):
        allocate_integer_quotas({"code": 0.0}, 10)


def test_document_selection_is_deterministic_train_only_and_within_quotas(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import select_documents

    index = tmp_path / "docs.jsonl"
    rows = [
        {"record_id": "a", "primary_category": "code", "split": "train", "source_id": "fixture-code", "license_review_status": "verified",
         "token_start": 0, "token_end_exclusive": 6, "content_sha256": "a"},
        {"record_id": "b", "primary_category": "code", "split": "train", "source_id": "fixture-code", "license_review_status": "verified",
         "token_start": 6, "token_end_exclusive": 14, "content_sha256": "b"},
        {"record_id": "c", "primary_category": "math-logic", "split": "train", "source_id": "fixture-math", "license_review_status": "verified",
         "token_start": 14, "token_end_exclusive": 20, "content_sha256": "c"},
    ]
    index.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    quotas = {"code": 10, "math-logic": 8}
    first, report = select_documents(index, quotas, 17, "audit-hash")
    second, _ = select_documents(index, quotas, 17, "audit-hash")
    assert first == second
    assert report["status"] == "document_selection_manifest_only_not_training_approval"
    assert report["input_document_index_sha256"]
    assert report["audit_sha256"] == "audit-hash"
    assert report["categories"]["code"]["selected_tokens"] <= 10
    assert report["categories"]["math-logic"]["selected_tokens"] <= 8
    assert all(row["split"] == "train" for row in first)



def test_streaming_document_selection_uses_sqlite_and_matches_compatibility_api(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import (
        select_documents,
        select_documents_to_files,
    )

    index = tmp_path / "streaming-index.jsonl"
    rows = [
        {"record_id": f"doc-{index}", "primary_category": "code", "split": "train",
         "source_id": "fixture-code", "license_review_status": "verified",
         "token_start": index * 10, "token_end_exclusive": index * 10 + 7,
         "content_sha256": f"hash-{index}"}
        for index in range(1050)
    ]
    index.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    quotas = {"code": 170}
    expected, expected_report = select_documents(index, quotas, 2026, "audit")
    output = tmp_path / "selected.jsonl"
    report_path = tmp_path / "selection-report.json"

    report = select_documents_to_files(
        index, quotas, 2026, output, report_path, "audit"
    )
    actual = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert actual == expected
    assert report == expected_report
    assert report["schema_version"] == "agi100m-document-selection-v2"
    assert report["selection_engine"] == {
        "type": "sqlite_external_sort",
        "candidate_batch_rows": 500,
        "python_candidate_list": False,
    }
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

def test_document_selection_rejects_held_out_and_missing_categories(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import select_documents

    index = tmp_path / "bad-index.jsonl"
    row = {"record_id": "v", "primary_category": "code", "split": "validation",
           "token_start": 0, "token_end_exclusive": 5}
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split=train"):
        select_documents(index, {"code": 10}, 1)
    row["split"] = "train"
    row.pop("primary_category")
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="primary_category"):
        select_documents(index, {"code": 10}, 1)


def test_document_selection_rejects_invalid_quotas_and_missing_identity(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import select_documents

    index = tmp_path / "identity.jsonl"
    row = {"primary_category": "code", "split": "train",
           "token_start": 0, "token_end_exclusive": 5}
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stable document identity"):
        select_documents(index, {"code": 10}, 1)
    row["record_id"] = "doc-1"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative integer"):
        select_documents(index, {"code": True}, 1)


def test_document_selection_rejects_unverified_source_rights(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import select_documents

    index = tmp_path / "pending-rights.jsonl"
    row = {
        "record_id": "doc-pending",
        "source_id": "source-pending",
        "license_review_status": "pending",
        "primary_category": "code",
        "split": "train",
        "token_start": 0,
        "token_end_exclusive": 5,
        "content_sha256": "pending-hash",
    }
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only verified sources"):
        select_documents(index, {"code": 10}, 17)


def test_document_selection_rejects_missing_source_identity(tmp_path) -> None:
    import json

    from scripts.plan_mixture_rebalance import select_documents

    index = tmp_path / "missing-source.jsonl"
    row = {
        "record_id": "doc-no-source",
        "license_review_status": "verified",
        "primary_category": "code",
        "split": "train",
        "token_start": 0,
        "token_end_exclusive": 5,
        "content_sha256": "no-source-hash",
    }
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="traceable source_id"):
        select_documents(index, {"code": 10}, 17)
