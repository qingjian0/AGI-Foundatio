# ruff: noqa: I001
from __future__ import annotations

import hashlib
import json

import pytest

from scripts.build_dynamic_mixture_schedule import build_dynamic_schedule
from scripts.compile_dynamic_mixture_schedule import compile_dynamic_schedule


BASELINE = {
    "zh-general": 0.32,
    "en-general": 0.18,
    "math-logic": 0.10,
    "code": 0.12,
    "science-tech": 0.10,
    "books-encyclopedia": 0.08,
    "education-tutorials": 0.05,
    "other-languages": 0.05,
}
GATES = {
    "source_rights_verified": True,
    "privacy_review_complete": True,
    "human_quality_review_complete": True,
    "deduplication_complete": True,
    "benchmark_contamination_review_complete": True,
    "split_isolation_verified": True,
}


def _seal(payload: dict) -> dict:
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    canonical = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def _dynamic() -> dict:
    return build_dynamic_schedule({
        "corpus_snapshot_id": "corpus-fixture-001",
        "proxy_experiment_id": "proxy-fixture-001",
        "seed_count": 3,
        "tokens_per_window": 1000,
        "baseline_shares": dict(BASELINE),
        "release_gates": dict(GATES),
        "windows": [
            {"validation_loss_by_seed": {
                f"seed-{seed}": {name: 2.0 for name in BASELINE}
                for seed in range(3)
            }},
            {"validation_loss_by_seed": {
                f"seed-{seed}": {
                    **{name: 2.0 for name in BASELINE},
                    "zh-general": 4.0,
                    "science-tech": 3.0,
                }
                for seed in range(3)
            }},
        ],
    })


def _training_manifest() -> dict:
    return {
        "schema_version": "agi100m-category-mixture-manifest-v1",
        "tokenizer_sha256": "a" * 64,
        "categories": {
            name: {"weight": weight, "min_weight": 0.0}
            for name, weight in BASELINE.items()
        },
    }


def _compile(dynamic: dict | None = None, manifest: dict | None = None) -> dict:
    dynamic = _dynamic() if dynamic is None else dynamic
    manifest = _training_manifest() if manifest is None else manifest
    dynamic_bytes = json.dumps(dynamic, ensure_ascii=False).encode("utf-8")
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    return compile_dynamic_schedule(
        dynamic,
        manifest,
        dynamic_schedule_bytes=dynamic_bytes,
        training_manifest_bytes=manifest_bytes,
    )


def test_compiler_emits_runtime_schema_with_pinned_inputs_and_exact_windows() -> None:
    result = _compile()
    assert result["schema_version"] == "agi100m-mixture-schedule-v1"
    assert result["status"] == "candidate_schedule_only_not_training_approval"
    assert result["target_training_tokens"] == 2000
    assert len(result["switch_points"]) == 2
    assert [point["at_tokens"] for point in result["switch_points"]] == [0, 1000]
    assert all(0 < point["max_l1_change"] <= 2.0 for point in result["switch_points"])
    assert len(result["mixture_manifest_sha256"]) == 64
    assert len(result["source_snapshot_sha256"]) == 64
    assert result["policy"]["training_approval"] is False
    assert all(result["source_release_gates"].values())
    assert "stochastic sampler" in result["policy"]["token_quotas_semantics"]


def test_compiler_is_deterministic() -> None:
    assert _compile() == _compile()


def test_compiler_rejects_dynamic_canonical_sha_mismatch() -> None:
    dynamic = _dynamic()
    dynamic["windows"][0]["sampling_shares"]["zh-general"] += 0.01
    with pytest.raises(ValueError, match="canonical manifest SHA-256 mismatch"):
        _compile(dynamic=dynamic)


def test_compiler_rejects_category_mismatch_without_alias_guessing() -> None:
    manifest = _training_manifest()
    del manifest["categories"]["science-tech"]
    with pytest.raises(ValueError, match="exactly match training manifest"):
        _compile(manifest=manifest)


def test_compiler_rejects_baseline_that_differs_from_manifest_weights() -> None:
    manifest = _training_manifest()
    manifest["categories"]["zh-general"]["weight"] = 0.20
    with pytest.raises(ValueError, match="differs from training manifest weight"):
        _compile(manifest=manifest)


def test_compiler_rejects_non_conserved_quota_even_with_valid_dynamic_sha() -> None:
    dynamic = _dynamic()
    dynamic["windows"][0]["token_quotas"]["zh-general"] += 1
    _seal(dynamic)
    with pytest.raises(ValueError, match="do not conserve"):
        _compile(dynamic=dynamic)


def test_compiler_rejects_non_contiguous_windows_even_with_valid_dynamic_sha() -> None:
    dynamic = _dynamic()
    dynamic["windows"][1]["token_start"] = 999
    _seal(dynamic)
    with pytest.raises(ValueError, match="contiguous and ordered"):
        _compile(dynamic=dynamic)


def test_compiler_enforces_manifest_minimum_sampling_weight() -> None:
    manifest = _training_manifest()
    manifest["categories"]["zh-general"]["min_weight"] = 0.50
    with pytest.raises(ValueError, match="below min_weight"):
        _compile(manifest=manifest)


def test_compiler_rejects_input_bytes_that_do_not_match_decoded_objects() -> None:
    dynamic = _dynamic()
    manifest = _training_manifest()
    with pytest.raises(ValueError, match="dynamic schedule bytes"):
        compile_dynamic_schedule(
            dynamic,
            manifest,
            dynamic_schedule_bytes=b"{}",
            training_manifest_bytes=json.dumps(manifest).encode("utf-8"),
        )


def test_compiler_rejects_nonproduction_schedule_status() -> None:
    dynamic = _dynamic()
    dynamic["status"] = "approved"
    _seal(dynamic)
    with pytest.raises(ValueError, match="dynamic schedule status"):
        _compile(dynamic=dynamic)

def test_compiler_rejects_missing_or_unresolved_embedded_release_gates() -> None:
    dynamic = _dynamic()
    del dynamic["release_gates"]["human_quality_review_complete"]
    _seal(dynamic)
    with pytest.raises(ValueError, match="unresolved release gates"):
        _compile(dynamic=dynamic)

    dynamic = _dynamic()
    dynamic["release_gates"]["source_rights_verified"] = False
    _seal(dynamic)
    with pytest.raises(ValueError, match="unresolved release gates"):
        _compile(dynamic=dynamic)


def test_compiled_schedule_is_accepted_by_existing_runtime_loader(tmp_path) -> None:
    from agi_ai.lm100m.mixture_schedule import apply_due_switches, load_mixture_schedule

    result = _compile()
    schedule_path = tmp_path / "runtime-schedule.json"
    schedule_path.write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )

    class SamplerContract:
        def __init__(self) -> None:
            self.manifest_sha256 = result["mixture_manifest_sha256"]
            self.category_names = tuple(sorted(BASELINE))
            self.min_weights = {name: 0.0 for name in BASELINE}
            self.weights = dict(BASELINE)

        def update_weights(self, candidate, *, max_l1_change=0.10):
            total = sum(candidate.values())
            normalized = {name: value / total for name, value in candidate.items()}
            distance = sum(abs(normalized[name] - self.weights[name]) for name in BASELINE)
            scale = min(1.0, max_l1_change / distance) if distance else 1.0
            self.weights = {
                name: self.weights[name] + scale * (normalized[name] - self.weights[name])
                for name in BASELINE
            }
            return dict(self.weights)

    sampler = SamplerContract()
    loaded, schedule_sha = load_mixture_schedule(schedule_path, sampler)
    assert len(loaded) == 2
    assert loaded[0]["at_tokens"] == 0
    assert loaded[1]["at_tokens"] == 1000
    assert len(schedule_sha) == 64
    next_index, applied = apply_due_switches(loaded, 0, 1000, sampler)
    assert next_index == 2
    assert len(applied) == 2
    assert sampler.weights == pytest.approx(loaded[-1]["category_weights"])
    for index, point in enumerate(loaded):
        previous = (
            _training_manifest()["categories"]
            if index == 0
            else loaded[index - 1]["category_weights"]
        )
        if index == 0:
            previous_weights = {
                name: value / sum(BASELINE.values()) for name, value in BASELINE.items()
            }
        else:
            previous_weights = previous
        expected_l1 = sum(
            abs(point["category_weights"][name] - previous_weights[name])
            for name in BASELINE
        )
        assert point["max_l1_change"] == pytest.approx(max(expected_l1, 1e-12))
