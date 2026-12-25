from __future__ import annotations

import copy

import pytest

from scripts.build_mixture_schedule import (
    MIXTURE_MANIFEST_SCHEMA,
    build_mixture_schedule,
)
from scripts.build_weighted_audit_feedback import build_weighted_feedback
from scripts.dynamic_mixture_scheduler import build_dynamic_mix


def _fixtures():
    rows = []
    strata = {}
    specs = [
        ("zh-general|source-a|cfg-a", "zh-general", "source-a", "cfg-a", 50, 50),
        ("zh-general|source-b|cfg-b", "zh-general", "source-b", "cfg-b", 100, 50),
        ("math-logic|source-c|cfg-c", "math-logic", "source-c", "cfg-c", 40, 40),
    ]
    for stratum, category, source_id, config, population, sample_count in specs:
        weight = population / sample_count
        strata[stratum] = {
            "primary_category": category,
            "source_id": source_id,
            "config": config,
            "population": population,
            "sampled": sample_count,
            "sampling_weight": weight,
        }
        for index in range(sample_count):
            quality = "high" if index % 4 else "low"
            relevance = "relevant" if index % 5 else "irrelevant"
            rows.append({
                "document_id": f"{source_id}-{index}",
                "primary_category": category,
                "audit_stratum": stratum,
                "audit_sampling_weight": weight,
                "source": {
                    "source_id": source_id,
                    "config": config,
                    "license_review_status": "pending",
                },
                "audited_category": category if index % 8 else "uncertain",
                "audited_source_relevance": relevance,
                "audited_language": "zh" if category == "zh-general" else "en",
                "audited_quality": quality,
                "audit_notes": "requires review" if index % 8 == 0 else "",
            })
    report = {
        "schema_version": "agi-100m-acquired-mixture-human-audit-v1",
        "status": "sample_manifest_only_pending_human_review",
        "sample_count": len(rows),
        "population_documents": sum(x["population"] for x in strata.values()),
        "seed": 20261212,
        "strata": strata,
        "source_provenance": {
            "workflow_run_id": 123,
            "artifact_id": 456,
            "artifact_digest": "sha256:" + "a" * 64,
        },
    }
    return rows, report


def test_feedback_is_weighted_shrunk_and_scheduler_compatible() -> None:
    rows, report = _fixtures()
    feedback = build_weighted_feedback(rows, report)

    zh = feedback["categories"]["zh-general"]["high_or_medium_quality_rate"]
    math_rate = feedback["categories"]["math-logic"]["high_or_medium_quality_rate"]
    assert 0.5 < zh < 0.75
    assert 0.5 < math_rate < 0.75
    assert feedback["schema_version"] == "agi-100m-weighted-audit-feedback-v1"
    assert feedback["status"] == "candidate_weighted_quality_feedback_not_training_approval"
    assert feedback["sample"]["source_run_id"] == 123
    assert feedback["diagnostics"]["zh-general"]["joint_quality_relevance"]["effective_sample_size"] > 50


def test_low_coverage_or_low_effective_n_omits_scheduler_signal() -> None:
    rows, report = _fixtures()
    for row in rows:
        if row["primary_category"] == "math-logic":
            row["audited_quality"] = None
            row["audited_source_relevance"] = None
    feedback = build_weighted_feedback(rows, report)
    assert "math-logic" not in feedback["categories"]
    assert feedback["diagnostics"]["math-logic"]["scheduler_feedback_eligible"] is False


def test_sample_weight_and_provenance_must_match_audit_report() -> None:
    rows, report = _fixtures()
    changed = copy.deepcopy(rows)
    changed[0]["audit_sampling_weight"] *= 2
    with pytest.raises(ValueError, match="sampling weight"):
        build_weighted_feedback(changed, report)

    changed = copy.deepcopy(rows)
    changed[0]["source"]["source_id"] = "wrong-source"
    with pytest.raises(ValueError, match="provenance"):
        build_weighted_feedback(changed, report)


def test_unknown_enum_and_uncertain_without_notes_fail() -> None:
    rows, report = _fixtures()
    changed = copy.deepcopy(rows)
    changed[0]["audited_quality"] = "excellent"
    with pytest.raises(ValueError, match="audited_quality"):
        build_weighted_feedback(changed, report)

    changed = copy.deepcopy(rows)
    changed[0]["audited_quality"] = "uncertain"
    changed[0]["audit_notes"] = ""
    with pytest.raises(ValueError, match="uncertain"):
        build_weighted_feedback(changed, report)


def test_minimum_threshold_and_prior_rules_are_checked() -> None:
    rows, report = _fixtures()
    with pytest.raises(ValueError, match="prior_rate must be 0.5"):
        build_weighted_feedback(rows, report, prior_rate=0.7)
    with pytest.raises(ValueError, match="min_labeled_records"):
        build_weighted_feedback(rows, report, min_labeled_records=0)


def test_duplicate_or_missing_document_ids_fail() -> None:
    rows, report = _fixtures()
    changed = copy.deepcopy(rows)
    changed[1]["document_id"] = changed[0]["document_id"]
    with pytest.raises(ValueError, match="duplicate document_id"):
        build_weighted_feedback(changed, report)

    changed = copy.deepcopy(rows)
    changed[0]["document_id"] = ""
    with pytest.raises(TypeError, match="document_id"):
        build_weighted_feedback(changed, report)


def test_feedback_flows_into_dynamic_scheduler_and_pinned_schedule() -> None:
    rows, report = _fixtures()
    feedback = build_weighted_feedback(rows, report)
    categories = sorted({
        "zh-general",
        "en-general",
        "math-logic",
        "code",
        "science-tech",
        "books-encyclopedia",
        "education-tutorials",
        "other-languages",
    })
    snapshot = {
        "snapshot_id": "fixture-2b",
        "source_snapshot": {"tokenizer_sha256": "b" * 64},
        "target_training_tokens": 800,
        "categories": {
            category: {"target_tokens": 100, "actual_tokens": 50}
            for category in categories
        },
    }
    manifest = {
        "schema_version": MIXTURE_MANIFEST_SCHEMA,
        "tokenizer_sha256": "b" * 64,
        "categories": {category: {} for category in categories},
    }
    no_feedback = build_dynamic_mix(snapshot, None, phase="middle", progress=0.5)
    schedule = build_mixture_schedule(
        snapshot,
        manifest,
        b'{"fixture":"snapshot"}',
        b'{"fixture":"manifest"}',
        [{
            "at_tokens": 0,
            "phase": "middle",
            "progress": 0.5,
            "feedback": feedback,
        }],
    )
    with_feedback = schedule["switch_points"][0]["category_weights"]

    assert set(with_feedback) == set(categories)
    assert sum(with_feedback.values()) == pytest.approx(1.0)
    assert schedule["stage_metadata"][0]["feedback_sha256"] is not None
    assert schedule["mixture_manifest_sha256"]
    assert with_feedback != no_feedback["category_weights"]
    assert "math-logic" in feedback["categories"]
    assert "en-general" not in feedback["categories"]
