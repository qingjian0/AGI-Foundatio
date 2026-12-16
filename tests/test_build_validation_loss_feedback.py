from __future__ import annotations

import copy
import hashlib
import json

import pytest

from scripts.build_validation_loss_feedback import build_validation_feedback, load_observations


def _context():
    context = {
        "training_mixture_manifest_sha256": "a" * 64,
        "validation_mixture_manifest_sha256": "b" * 64,
        "tokenizer_sha256": "c" * 64,
        "model_config_sha256": "d" * 64,
        "sequence_length": 128,
        "batch_size": 4,
        "eval_batches": 8,
        "validation_seed": 18,
    }
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    return context, digest


def _observations():
    context, digest = _context()
    return [
        {
            "schema_version": "agi100m-domain-validation-observation-v1",
            "context": context,
            "context_sha256": digest,
            "step": 0,
            "tokens_seen": 0,
            "domain_validation_loss": {"zh-general": 5.0, "en-general": 4.0},
        },
        {
            "schema_version": "agi100m-domain-validation-observation-v1",
            "context": context,
            "context_sha256": digest,
            "step": 100,
            "tokens_seen": 1_000_000,
            "domain_validation_loss": {"zh-general": 4.0, "en-general": 3.6},
        },
    ]


def test_validation_ratios_and_audit_feedback_merge() -> None:
    observations = _observations()
    audit = {
        "schema_version": "agi-100m-weighted-audit-feedback-v1",
        "categories": {"zh-general": {"high_or_medium_quality_rate": 0.7}},
    }
    feedback = build_validation_feedback(
        observations,
        audit_feedback=audit,
        observations_sha256="e" * 64,
        audit_feedback_sha256="f" * 64,
    )
    assert feedback["categories"]["zh-general"]["validation_loss_ratio"] == pytest.approx(0.8)
    assert feedback["categories"]["zh-general"]["high_or_medium_quality_rate"] == 0.7
    assert feedback["categories"]["en-general"]["validation_loss_ratio"] == pytest.approx(0.9)
    assert feedback["validation"]["baseline_step"] == 0
    assert feedback["validation"]["current_step"] == 100
    assert feedback["status"] == "candidate_validation_feedback_not_training_approval"


def test_mixed_context_or_category_sets_fail() -> None:
    changed = copy.deepcopy(_observations())
    changed[1]["context"]["validation_mixture_manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="context SHA-256 mismatch"):
        build_validation_feedback(changed)

    changed = copy.deepcopy(_observations())
    changed[1]["domain_validation_loss"].pop("en-general")
    with pytest.raises(ValueError, match="category sets"):
        build_validation_feedback(changed)


def test_invalid_baseline_and_loss_values_fail() -> None:
    observations = _observations()
    observations[0]["domain_validation_loss"]["zh-general"] = 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        build_validation_feedback(observations)

    no_baseline = copy.deepcopy(_observations())[1:]
    later = copy.deepcopy(no_baseline[0])
    later["step"] = 200
    later["tokens_seen"] = 2_000_000
    no_baseline.append(later)
    with pytest.raises(ValueError, match="step-0 baseline"):
        build_validation_feedback(no_baseline)


def test_unknown_audit_categories_and_field_collisions_fail() -> None:
    audit = {
        "schema_version": "agi-100m-weighted-audit-feedback-v1",
        "categories": {"math-logic": {"high_or_medium_quality_rate": 0.7}},
    }
    with pytest.raises(ValueError, match="absent from validation history"):
        build_validation_feedback(_observations(), audit_feedback=audit)

    audit = {
        "schema_version": "agi-100m-weighted-audit-feedback-v1",
        "categories": {"zh-general": {"validation_loss_ratio": 0.3}},
    }
    with pytest.raises(ValueError, match="collides"):
        build_validation_feedback(_observations(), audit_feedback=audit)


def test_observation_loader_requires_baseline_and_context_consistency(tmp_path) -> None:
    path = tmp_path / "validation.jsonl"
    rows = _observations()
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    loaded = load_observations(path)
    assert [item["step"] for item in loaded] == [0, 100]
    path.write_text(json.dumps(rows[1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="step-0 baseline"):
        load_observations(path)

def test_validation_feedback_flows_into_mixture_schedule() -> None:
    from scripts.build_mixture_schedule import build_mixture_schedule

    observations = _observations()
    observations[-1]["domain_validation_loss"] = {
        "zh-general": 6.0,
        "en-general": 3.2,
    }
    feedback = build_validation_feedback(observations)

    snapshot = {
        "snapshot_id": "integration-fixture-v1",
        "source_snapshot": {"tokenizer_sha256": "c" * 64},
        "target_training_tokens": 1_000,
        "categories": {
            "zh-general": {"target_tokens": 500, "actual_tokens": 100},
            "en-general": {"target_tokens": 500, "actual_tokens": 100},
        },
    }
    training_manifest = {
        "schema_version": "agi100m-category-mixture-manifest-v1",
        "tokenizer_sha256": "c" * 64,
        "categories": {
            "zh-general": {"weight": 0.5, "shards": [{}]},
            "en-general": {"weight": 0.5, "shards": [{}]},
        },
    }
    stages = [
        {"at_tokens": 0, "phase": "late", "progress": 0.2},
        {
            "at_tokens": 500,
            "phase": "late",
            "progress": 0.8,
            "feedback": feedback,
        },
    ]
    schedule = build_mixture_schedule(
        snapshot,
        training_manifest,
        b'{"snapshot":"fixture"}',
        b'{"manifest":"fixture"}',
        stages,
    )

    initial, updated = schedule["switch_points"]
    assert initial["category_weights"]["zh-general"] == pytest.approx(0.5)
    assert updated["category_weights"]["zh-general"] > initial["category_weights"]["zh-general"]
    assert updated["category_weights"]["en-general"] < initial["category_weights"]["en-general"]
    assert sum(updated["category_weights"].values()) == pytest.approx(1.0)
    assert schedule["stage_metadata"][1]["feedback_sha256"]
    assert schedule["stage_metadata"][1]["diagnostics"]["zh-general"]["validation_loss_factor"] == pytest.approx(1.2)
    assert schedule["stage_metadata"][1]["diagnostics"]["en-general"]["validation_loss_factor"] == pytest.approx(0.8)
