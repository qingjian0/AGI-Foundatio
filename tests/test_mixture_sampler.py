# ruff: noqa: I001
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

from agi_ai.lm100m.mixture_sampler import CategoryMixtureSampler
from agi_ai.token_storage import RAW_INT32_FORMAT
from agi_ai.lm100m.mixture_schedule import (
    SCHEDULE_SCHEMA,
    SCHEDULE_STATUS,
    load_mixture_schedule,
)
from scripts.pretrain_lm100m import main as pretrain_main


TOKENIZER_SHA256 = "a" * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _review_entry(source_id: str, revision: str) -> dict:
    return {
        "source_id": source_id,
        "source_url": f"https://example.invalid/{source_id}",
        "license": "MIT",
        "license_url": "https://opensource.org/license/mit/",
        "collected_at": "2026-12-14",
        "license_review_status": "verified",
        "reviewed_by": "fixture-reviewer",
        "dataset_revision": revision,
        "configs": ["default-config"],
    }


def _build_manifest(
    root: Path,
    split: str,
    *,
    alpha_max_exposure: float | None = None,
    review_status: str = "verified",
    storage_format: str = "torch",
    tokenizer_sha256: str = TOKENIZER_SHA256,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    source_ids = {
        "zh-general": ("fixture/zh", "revision-zh"),
        "en-general": ("fixture/en", "revision-en"),
    }
    register = {}
    for category, (source_id, revision) in source_ids.items():
        entry = _review_entry(source_id, revision)
        entry["license_review_status"] = review_status
        register[source_id] = entry
    register_path = root / "source-review.json"
    register_path.write_text(
        json.dumps(register, sort_keys=True), encoding="utf-8"
    )

    categories = {}
    for category, (source_id, revision) in source_ids.items():
        tokens = (torch.arange(512, dtype=torch.int32) % 256).clone()
        if storage_format == "torch":
            token_path = root / f"{split}-{category}.pt"
            torch.save(tokens, token_path)
            token_metadata = {"storage_format": "torch"}
            shard_storage_format = "torch"
        elif storage_format == "raw-int32":
            token_path = root / f"{split}-{category}.i32"
            token_path.write_bytes(struct.pack("<" + "i" * tokens.numel(), *tokens.tolist()))
            token_metadata = {
                "storage_format": RAW_INT32_FORMAT,
                "byte_order": "little",
                "token_file_bytes": token_path.stat().st_size,
            }
            shard_storage_format = "raw-int32"
        else:
            raise ValueError(f"unsupported fixture storage format: {storage_format}")
        token_manifest = {
            "split": split,
            "tokens": int(tokens.numel()),
            "dtype": "int32",
            **token_metadata,
            "tokenizer_sha256": tokenizer_sha256,
            "token_id_min": int(tokens.min()),
            "token_id_max": int(tokens.max()),
            "output_sha256": _sha256(token_path),
        }
        token_manifest_path = root / f"{split}-{category}.manifest.json"
        token_manifest_path.write_text(
            json.dumps(token_manifest, sort_keys=True), encoding="utf-8"
        )
        categories[category] = {
            "weight": 0.75 if category == "zh-general" else 0.25,
            "max_exposure": alpha_max_exposure if category == "zh-general" else None,
            "shards": [{
                "source_id": source_id,
                "dataset_revision": revision,
                "config": "default-config",
                "declared_license": "MIT",
                "split": split,
                "tokens_path": token_path.name,
                "token_manifest_path": token_manifest_path.name,
                "token_manifest_sha256": _sha256(token_manifest_path),
                "storage_format": shard_storage_format,
            }],
        }

    mixture_manifest = {
        "schema_version": "agi100m-category-mixture-manifest-v1",
        "tokenizer_sha256": tokenizer_sha256,
        "source_review_register": {
            "path": register_path.name,
            "sha256": _sha256(register_path),
        },
        "categories": categories,
    }
    manifest_path = root / f"{split}-mixture.json"
    manifest_path.write_text(
        json.dumps(mixture_manifest, sort_keys=True), encoding="utf-8"
    )
    return manifest_path


def test_category_sampler_is_deterministic_and_matches_weights(tmp_path: Path) -> None:
    manifest = _build_manifest(tmp_path, "train")
    sampler = CategoryMixtureSampler(manifest, seed=17)
    observed = {"zh-general": 0, "en-general": 0}
    for _ in range(1200):
        _, categories = sampler.sample_batch(1, 8, torch.device("cpu"))
        observed[categories[0]] += 1
    zh_fraction = observed["zh-general"] / sum(observed.values())
    assert 0.70 <= zh_fraction <= 0.80
    assert sum(item["sampled_tokens"] for item in sampler.metrics().values()) == 1200 * 7


def test_sampler_checkpoint_restores_exact_next_batch(tmp_path: Path) -> None:
    manifest = _build_manifest(tmp_path, "train")
    sampler = CategoryMixtureSampler(manifest, seed=19)
    sampler.sample_batch(5, 12, torch.device("cpu"))
    checkpoint = sampler.state_dict()
    expected_batch, expected_categories = sampler.sample_batch(
        16, 12, torch.device("cpu")
    )

    resumed = CategoryMixtureSampler(manifest, seed=999)
    resumed.load_state_dict(checkpoint)
    actual_batch, actual_categories = resumed.sample_batch(
        16, 12, torch.device("cpu")
    )
    torch.testing.assert_close(actual_batch, expected_batch)
    assert actual_categories == expected_categories
    assert resumed.metrics() == sampler.metrics()


def test_weight_updates_obey_l1_change_bound(tmp_path: Path) -> None:
    manifest = _build_manifest(tmp_path, "train")
    sampler = CategoryMixtureSampler(manifest, seed=23)
    before = dict(sampler.weights)
    after = sampler.update_weights(
        {"zh-general": 0.1, "en-general": 0.9},
        max_l1_change=0.1,
    )
    change = sum(abs(after[name] - before[name]) for name in before)
    assert change <= 0.1000001
    assert sum(after.values()) == pytest.approx(1.0)


def test_sampler_enforces_repeat_exposure_caps(tmp_path: Path) -> None:
    manifest = _build_manifest(
        tmp_path, "train", alpha_max_exposure=0.05
    )
    sampler = CategoryMixtureSampler(manifest, seed=29)
    alpha_cap = 0.05 * sampler.unique_tokens["zh-general"]
    for _ in range(20):
        _, labels = sampler.sample_batch(1, 8, torch.device("cpu"))
        if labels[0] == "zh-general":
            break
    assert sampler.sampled_tokens["zh-general"] <= alpha_cap
    with pytest.raises(RuntimeError, match="repeat-exposure cap"):
        while sampler._category_available("zh-general", 7):
            sampler.sample_batch(
                1, 8, torch.device("cpu"), force_category="zh-general"
            )
        sampler.sample_batch(
            1, 8, torch.device("cpu"), force_category="zh-general"
        )


def test_sampler_rejects_unverified_source_register(tmp_path: Path) -> None:
    manifest = _build_manifest(
        tmp_path, "train", review_status="pending"
    )
    with pytest.raises(ValueError, match="not rights-verified"):
        CategoryMixtureSampler(manifest)


def test_sampler_rejects_tokenizer_or_split_mismatch(tmp_path: Path) -> None:
    manifest = _build_manifest(tmp_path, "validation")
    with pytest.raises(ValueError, match="split must be"):
        CategoryMixtureSampler(manifest, expected_split="train")


def test_pretraining_uses_sampler_and_restores_sampler_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    validation_manifest = _build_manifest(tmp_path / "data", "validation")
    checkpoint = tmp_path / "category-pretrain.pt"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(checkpoint),
        "--steps", "1",
        "--total-steps", "4",
        "--batch-size", "2",
        "--sequence-length", "8",
        "--eval-interval", "1",
        "--eval-batches", "1",
        "--small-model",
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert first["training_token_storage_format"] == "category-mixture"
    assert first["mixture_sampler"]["schema_version"] == "agi100m-category-sampler-state-v1"
    assert first["validation_mixture_manifest_sha256"] is not None

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert sum(resumed["mixture_sampler"]["sampled_tokens"].values()) == 28



def test_pretraining_applies_token_threshold_schedule_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    validation_manifest = _build_manifest(tmp_path / "data", "validation")
    sampler = CategoryMixtureSampler(train_manifest, seed=17)
    schedule_path = tmp_path / "mixture-schedule.json"
    schedule = {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": sampler.manifest_sha256,
        "switch_points": [
            {
                "at_tokens": 0,
                "category_weights": {"zh-general": 0.75, "en-general": 0.25},
                "max_l1_change": 2.0,
            },
            {
                "at_tokens": 14,
                "category_weights": {"zh-general": 0.25, "en-general": 0.75},
                "max_l1_change": 2.0,
            },
        ],
    }
    schedule_path.write_text(json.dumps(schedule, sort_keys=True), encoding="utf-8")
    schedule_sha256 = _sha256(schedule_path)
    checkpoint = tmp_path / "scheduled-pretrain.pt"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--mixture-schedule", str(schedule_path),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(checkpoint),
        "--steps", "2",
        "--total-steps", "5",
        "--batch-size", "2",
        "--sequence-length", "8",
        "--small-model",
        "--device", "cpu",
    ]

    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert first["tokens_seen"] == 28
    assert first["mixture_schedule_sha256"] == schedule_sha256
    assert first["mixture_schedule_index"] == 2
    assert first["mixture_sampler"]["weights"]["zh-general"] == pytest.approx(0.25)
    assert first["mixture_sampler"]["weights"]["en-general"] == pytest.approx(0.75)

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["tokens_seen"] == 56
    assert resumed["mixture_schedule_index"] == 2
    assert resumed["mixture_sampler"]["weights"] == first["mixture_sampler"]["weights"]


def test_schedule_rejects_non_monotonic_token_thresholds(tmp_path: Path) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    sampler = CategoryMixtureSampler(train_manifest, seed=31)
    schedule_path = tmp_path / "invalid-mixture-schedule.json"
    schedule = {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": sampler.manifest_sha256,
        "switch_points": [
            {
                "at_tokens": 0,
                "category_weights": {"zh-general": 0.75, "en-general": 0.25},
                "max_l1_change": 2.0,
            },
            {
                "at_tokens": 0,
                "category_weights": {"zh-general": 0.25, "en-general": 0.75},
                "max_l1_change": 2.0,
            },
        ],
    }
    schedule_path.write_text(json.dumps(schedule), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_mixture_schedule(schedule_path, sampler)


def test_disk_backed_gate_rejects_torch_and_accepts_raw_int32(tmp_path: Path) -> None:
    torch_manifest = _build_manifest(tmp_path / "torch", "train")
    with pytest.raises(ValueError, match="raw-int32-le storage"):
        CategoryMixtureSampler(torch_manifest, require_disk_backed_tokens=True)

    raw_manifest = _build_manifest(
        tmp_path / "raw", "train", storage_format="raw-int32"
    )
    sampler = CategoryMixtureSampler(
        raw_manifest, require_disk_backed_tokens=True, verify_token_sha256=True
    )
    assert all(
        shard["tokens"].dtype == torch.int32
        for category in sampler.categories.values()
        for shard in category["shards"]
    )


def test_pretraining_cli_pins_disk_backed_train_and_validation_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_manifest = _build_manifest(
        tmp_path / "data", "train", storage_format="raw-int32"
    )
    validation_manifest = _build_manifest(
        tmp_path / "validation", "validation", storage_format="raw-int32"
    )
    checkpoint = tmp_path / "disk-backed-pretrain.pt"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(checkpoint),
        "--steps", "1",
        "--total-steps", "3",
        "--batch-size", "1",
        "--sequence-length", "8",
        "--small-model",
        "--device", "cpu",
        "--require-disk-backed-tokens",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["training_disk_backed_tokens_required"] is True
    assert state["training_token_storage_format"] == "category-mixture"
    assert state["validation_mixture_manifest_sha256"] is not None

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert resumed["training_disk_backed_tokens_required"] is True

    without_disk_gate = [
        item for item in arguments if item != "--require-disk-backed-tokens"
    ] + ["--resume"]
    monkeypatch.setattr(sys, "argv", without_disk_gate)
    with pytest.raises(ValueError, match="must match the checkpoint"):
        pretrain_main()



def test_pretraining_rejects_training_validation_tokenizer_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    validation_manifest = _build_manifest(
        tmp_path / "data", "validation", tokenizer_sha256="b" * 64
    )
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(tmp_path / "must-not-train.pt"),
        "--steps", "1",
        "--total-steps", "2",
        "--batch-size", "1",
        "--sequence-length", "8",
        "--small-model",
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(ValueError, match="tokenizer SHA-256 values must match"):
        pretrain_main()

def test_pretraining_exports_fixed_domain_validation_history_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    validation_manifest = _build_manifest(tmp_path / "data", "validation")
    checkpoint = tmp_path / "validation-history.pt"
    observations_path = tmp_path / "domain-validation.jsonl"
    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--validation-mixture-manifest", str(validation_manifest),
        "--validation-metrics-output", str(observations_path),
        "--checkpoint", str(checkpoint),
        "--steps", "2",
        "--total-steps", "4",
        "--batch-size", "1",
        "--sequence-length", "8",
        "--eval-interval", "1",
        "--eval-batches", "1",
        "--small-model",
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    first_rows = [json.loads(line) for line in observations_path.read_text().splitlines()]
    assert [row["step"] for row in first_rows] == [0, 1, 2]
    assert first_rows[0]["tokens_seen"] == 0
    assert first_rows[-1]["tokens_seen"] == 14
    assert first_state["domain_validation_metrics_enabled"] is True
    assert first_state["domain_validation_metrics_context_sha256"] == first_rows[0]["context_sha256"]
    assert all(
        set(row["domain_validation_loss"]) == {"en-general", "zh-general"}
        for row in first_rows
    )

    monkeypatch.setattr(sys, "argv", arguments + ["--resume"])
    pretrain_main()
    resumed_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rows_after_resume = [json.loads(line) for line in observations_path.read_text().splitlines()]
    assert [row["step"] for row in rows_after_resume] == [0, 1, 2, 3, 4]
    assert resumed_state["step"] == 4

    without_metrics = [
        item for item in arguments
        if item not in {"--validation-metrics-output", str(observations_path)}
    ] + ["--resume"]
    monkeypatch.setattr(sys, "argv", without_metrics)
    with pytest.raises(ValueError, match="must match the checkpoint"):
        pretrain_main()


def test_pretraining_allows_future_only_schedule_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_manifest = _build_manifest(tmp_path / "data", "train")
    validation_manifest = _build_manifest(tmp_path / "data", "validation")
    sampler = CategoryMixtureSampler(train_manifest, seed=27)
    checkpoint = tmp_path / "handoff-pretrain.pt"

    first_point = {
        "at_tokens": 0,
        "category_weights": {"zh-general": 0.75, "en-general": 0.25},
        "max_l1_change": 2.0,
    }
    original_schedule = {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": sampler.manifest_sha256,
        "switch_points": [
            first_point,
            {
                "at_tokens": 56,
                "category_weights": {"zh-general": 0.75, "en-general": 0.25},
                "max_l1_change": 2.0,
            },
        ],
    }
    original_path = tmp_path / "schedule-original.json"
    original_path.write_text(
        json.dumps(original_schedule, sort_keys=True), encoding="utf-8"
    )
    original_sha256 = _sha256(original_path)

    arguments = [
        "pretrain_lm100m.py",
        "--mixture-manifest", str(train_manifest),
        "--mixture-schedule", str(original_path),
        "--validation-mixture-manifest", str(validation_manifest),
        "--checkpoint", str(checkpoint),
        "--steps", "2",
        "--total-steps", "4",
        "--batch-size", "2",
        "--sequence-length", "8",
        "--small-model",
        "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    pretrain_main()
    first = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert first["tokens_seen"] == 28
    assert first["mixture_schedule_index"] == 1
    assert first["mixture_schedule_applied_prefix"] == [{
        "at_tokens": 0,
        "category_weights": {"zh-general": 0.75, "en-general": 0.25},
        "max_l1_change": 2.0,
    }]
    assert first["mixture_schedule_sha256"] == original_sha256

    replacement_schedule = {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": sampler.manifest_sha256,
        "switch_points": [
            first_point,
            {
                "at_tokens": 42,
                "category_weights": {"zh-general": 0.25, "en-general": 0.75},
                "max_l1_change": 2.0,
            },
        ],
    }
    replacement_path = tmp_path / "schedule-replacement.json"
    replacement_path.write_text(
        json.dumps(replacement_schedule, sort_keys=True), encoding="utf-8"
    )
    replacement_sha256 = _sha256(replacement_path)
    resumed_arguments = list(arguments)
    resumed_arguments[resumed_arguments.index("--mixture-schedule") + 1] = str(replacement_path)
    resumed_arguments[resumed_arguments.index("--steps") + 1] = "1"
    resumed_arguments.extend(["--resume", "--allow-mixture-schedule-transition"])
    monkeypatch.setattr(sys, "argv", resumed_arguments)
    pretrain_main()

    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed["step"] == 3
    assert resumed["tokens_seen"] == 42
    assert resumed["mixture_schedule_sha256"] == replacement_sha256
    assert resumed["mixture_schedule_index"] == 2
    assert resumed["mixture_sampler"]["weights"]["zh-general"] == pytest.approx(0.25)
    assert resumed["mixture_sampler"]["weights"]["en-general"] == pytest.approx(0.75)
    assert resumed["mixture_schedule_transition_history"] == [{
        "from_schedule_sha256": original_sha256,
        "to_schedule_sha256": replacement_sha256,
        "at_tokens_seen": 28,
        "applied_prefix_length": 1,
        "first_new_switch_at_tokens": 42,
    }]

    tampered_schedule = {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": sampler.manifest_sha256,
        "switch_points": [
            {
                "at_tokens": 0,
                "category_weights": {"zh-general": 0.5, "en-general": 0.5},
                "max_l1_change": 2.0,
            },
            replacement_schedule["switch_points"][1],
        ],
    }
    tampered_path = tmp_path / "schedule-tampered-prefix.json"
    tampered_path.write_text(
        json.dumps(tampered_schedule, sort_keys=True), encoding="utf-8"
    )
    tampered_arguments = list(resumed_arguments)
    tampered_arguments[tampered_arguments.index("--mixture-schedule") + 1] = str(tampered_path)
    monkeypatch.setattr(sys, "argv", tampered_arguments)
    with pytest.raises(ValueError, match="preserve every previously applied switch point"):
        pretrain_main()
