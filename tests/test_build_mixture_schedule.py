from __future__ import annotations

import hashlib

import pytest

from scripts.build_mixture_schedule import build_mixture_schedule


@pytest.fixture
def snapshot() -> dict:
    targets = {
        "zh-general": 640_000_000,
        "en-general": 360_000_000,
        "math-logic": 200_000_000,
        "code": 240_000_000,
        "science-tech": 200_000_000,
        "books-encyclopedia": 160_000_000,
        "education-tutorials": 100_000_000,
        "other-languages": 100_000_000,
    }
    actuals = {
        "zh-general": 79_813_135,
        "en-general": 108_544_337,
        "math-logic": 531_128_879,
        "code": 153_993_689,
        "science-tech": 49_143_730,
        "books-encyclopedia": 90_232_437,
        "education-tutorials": 104_882_957,
        "other-languages": 89_909_445,
    }
    return {
        "snapshot_id": "fixture-v1",
        "source_snapshot": {"tokenizer_sha256": "a" * 64},
        "target_training_tokens": 2_000_000_000,
        "categories": {
            name: {"target_tokens": target, "actual_tokens": actuals[name]}
            for name, target in targets.items()
        },
    }


@pytest.fixture
def training_manifest(snapshot: dict) -> dict:
    return {
        "schema_version": "agi100m-category-mixture-manifest-v1",
        "tokenizer_sha256": "a" * 64,
        "source_review_register": {"path": "source-review.json", "sha256": "b" * 64},
        "categories": {
            name: {"weight": item["target_tokens"] / 2_000_000_000, "shards": [{}]}
            for name, item in snapshot["categories"].items()
        },
    }


def test_builder_emits_hash_pinned_normalized_schedule(
    snapshot: dict, training_manifest: dict
) -> None:
    snapshot_bytes = b'{"snapshot_id":"fixture-v1"}'
    manifest_bytes = b'{"manifest_id":"fixture-manifest"}'
    stages = [
        {"at_tokens": 0, "phase": "warmup"},
        {"at_tokens": 400_000_000, "phase": "middle"},
        {"at_tokens": 1_200_000_000, "phase": "late"},
    ]
    result = build_mixture_schedule(
        snapshot, training_manifest, snapshot_bytes, manifest_bytes, stages
    )

    assert result["status"] == "candidate_schedule_only_not_training_approval"
    assert result["mixture_manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    assert result["source_snapshot_sha256"] == hashlib.sha256(snapshot_bytes).hexdigest()
    assert [point["at_tokens"] for point in result["switch_points"]] == [
        0, 400_000_000, 1_200_000_000
    ]
    for point in result["switch_points"]:
        assert set(point["category_weights"]) == set(training_manifest["categories"])
        assert sum(point["category_weights"].values()) == pytest.approx(1.0)
    assert [meta["progress"] for meta in result["stage_metadata"]] == pytest.approx([
        0.0, 0.2, 0.6
    ])
    assert result["switch_points"][0]["max_l1_change"] == 2.0
    assert result["switch_points"][1]["max_l1_change"] == 0.10
    assert result["stage_metadata"][1]["phase"] == "middle"


def test_builder_rejects_mismatched_categories_or_manifest_schema(
    snapshot: dict, training_manifest: dict
) -> None:
    del training_manifest["categories"]["zh-general"]
    with pytest.raises(ValueError, match="category sets must match"):
        build_mixture_schedule(
            snapshot, training_manifest, b"{}", b"{}", [
                {"at_tokens": 0, "phase": "warmup"}
            ]
        )


def test_builder_rejects_bad_thresholds_or_progress(
    snapshot: dict, training_manifest: dict
) -> None:
    schedules = [
        (
            [
                {"at_tokens": 0, "phase": "warmup"},
                {"at_tokens": 0, "phase": "middle"},
            ],
            "strictly increasing",
        ),
        (
            [{"at_tokens": 100, "phase": "warmup"}],
            "first stage must start",
        ),
        (
            [
                {"at_tokens": 0, "phase": "warmup"},
                {"at_tokens": 2_000_000_001, "phase": "late"},
            ],
            "exceeds target_training_tokens",
        ),
    ]
    for stages, message in schedules:
        with pytest.raises(ValueError, match=message):
            build_mixture_schedule(snapshot, training_manifest, b"{}", b"{}", stages)
    with pytest.raises(ValueError, match="non-decreasing"):
        build_mixture_schedule(
            snapshot, training_manifest, b"{}", b"", [
                {"at_tokens": 0, "phase": "warmup", "progress": 0.5},
                {"at_tokens": 10, "phase": "late", "progress": 0.4},
            ]
        )


def test_feedback_changes_schedule_weights_and_is_auditable(
    snapshot: dict, training_manifest: dict
) -> None:
    stages = [
        {"at_tokens": 0, "phase": "late", "progress": 0.5},
        {
            "at_tokens": 800,
            "phase": "late",
            "progress": 0.8,
            "feedback": {
                "categories": {
                    "zh-general": {"high_or_medium_quality_rate": 0.95},
                    "science-tech": {"high_or_medium_quality_rate": 0.35},
                }
            },
        },
    ]
    result = build_mixture_schedule(snapshot, training_manifest, b"{}", b"{}", stages)
    before, after = result["switch_points"]
    assert after["category_weights"]["zh-general"] > before["category_weights"]["zh-general"]
    assert result["stage_metadata"][1]["feedback_sha256"]
    assert result["policy"]["training_approval"] is False



def test_builder_rejects_snapshot_and_train_manifest_tokenizer_mismatch(
    snapshot: dict, training_manifest: dict
) -> None:
    training_manifest["tokenizer_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="same tokenizer SHA-256"):
        build_mixture_schedule(snapshot, training_manifest, b"{}", b"{}", [
            {"at_tokens": 0, "phase": "warmup"}
        ])
