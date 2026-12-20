from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from scripts import evaluate_native_model_capabilities as evaluator
from scripts import train_agi_100m_linear_attention as trainer


ROOT = Path(__file__).resolve().parents[1]
ANC_MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def _tiny_anc(tmp_path: Path) -> tuple[Path, dict]:
    manifest = json.loads(ANC_MANIFEST.read_text(encoding="utf-8"))
    manifest["architecture"].update(
        hidden_width=16,
        group_dim=4,
        feed_forward_width=32,
        layer_count=2,
        context_length=32,
    )
    manifest["target_trainable_parameters"] = 7_552
    manifest["parameter_accounting"]["formula_trainable_parameters"] = 7_552
    path = tmp_path / "anc-tiny-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, trainer.load_model_candidate(path)[1]


def test_anc_model_factory_uses_training_context_not_hard_runtime_limit(tmp_path: Path) -> None:
    from agi_ai.anc_omega import ANCOmegaModel

    path, _ = _tiny_anc(tmp_path)
    model, model_id, hard_limit, training_context = evaluator._build_model(
        "anc_omega", None, evaluator.DEFAULT_FAMILY_MANIFEST, 128, path,
    )
    assert isinstance(model, ANCOmegaModel)
    assert model.count_parameters() == 7_552
    assert model_id == "ANC-OMEGA-GROUPED-TANH-EXACT"
    assert hard_limit is None
    assert training_context == 32


def test_anc_checkpoint_loads_strictly_and_runs_shared_capability_suite(tmp_path: Path) -> None:
    manifest_path, candidate = _tiny_anc(tmp_path)
    torch.manual_seed(41)
    model = trainer.build_training_model(candidate, activation_checkpoint_chunk_size=4)
    checkpoint = tmp_path / "anc-tiny-checkpoint.pt"
    torch.save(
        {
            "schema_version": "agi-100m-anc-omega-checkpoint-v1",
            "parameter_count": model.count_parameters(),
            "model_state_dict": model.state_dict(),
        },
        checkpoint,
    )
    output = tmp_path / "report.json"
    args = Namespace(
        checkpoint=checkpoint,
        checkpoint_provenance="test-fixture-only",
        threads=1,
        examples_per_task=1,
        long_context_repetitions=1,
        memory_capacity=128,
        device="cpu",
        model="anc_omega",
        candidate_id=None,
        family_manifest=evaluator.DEFAULT_FAMILY_MANIFEST,
        anc_model_manifest=manifest_path,
        seed=43,
        context_lengths=[256, 512],
        evidence_positions=[0.05, 0.95],
        output=output,
    )
    report = evaluator.run(args)
    assert report["status"] == "completed"
    assert report["model"]["model_family"] == "anc_omega"
    assert report["model"]["parameter_count"] == 7_552
    assert report["model"]["training_context_bytes"] == 32
    assert report["model"]["hard_runtime_context_limit_bytes"] is None
    assert report["model"]["checkpoint_sha256"] == evaluator._sha256_file(checkpoint)
    assert report["reproducibility"]["anc_model_manifest_sha256"] == (
        evaluator._sha256_file(manifest_path)
    )
    assert set(report["evaluation"]["heldout_suite"]["per_task"]) == {
        "causal_intervention",
        "compositional_rules",
        "delayed_retrieval",
        "grid_planning",
        "selective_unknown",
    }
    for length in ("256", "512"):
        row = report["evaluation"]["long_context_retrieval"]["results"][length]
        assert row["status"] == "measured"
        assert row["length_status"] == "length_extrapolation"
        assert set(row["evidence_positions"]) == {"0.05", "0.95"}
    assert report["runtime"]["wall_seconds"] > 0
    assert report["runtime"]["process_peak_rss_bytes"] > 0
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "completed"


def test_safe_checkpoint_reader_rejects_unknown_payload(tmp_path: Path) -> None:
    path = tmp_path / "invalid.pt"
    torch.save({"not_state": "payload"}, path)
    with pytest.raises(ValueError, match="model_state_dict"):
        evaluator._read_state_dict(path, torch.device("cpu"))


def test_hash_reader_is_streaming_and_matches_hashlib(tmp_path: Path) -> None:
    data = bytes(range(256)) * 8192
    path = tmp_path / "payload.bin"
    path.write_bytes(data)
    import hashlib

    assert evaluator._sha256_file(path) == hashlib.sha256(data).hexdigest()
