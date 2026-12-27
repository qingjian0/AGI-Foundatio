"""Test the CPU opt-in with a real ANC and synthetic-only approval fixtures."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from scripts import evaluate_anc_omega_byte as evaluator
from scripts import train_agi_100m_linear_attention as trainer
from test_agi_100m_training import _write_release_fixture

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def setup_fixture(directory, patch, selected):
    corpus, release, registry, mixture, approvals, review, payload = _write_release_fixture(directory)
    manifest = json.loads(MANIFEST.read_text())
    manifest["architecture"].update(hidden_width=32, group_dim=8,
                                    feed_forward_width=64, layer_count=2, context_length=16)
    # Exact same formula as the model. Synthetic test only.
    count = 256*32+2*32+2*(2*32*32+4*8*8+2*32*64+64+5*32)
    manifest["target_trainable_parameters"] = count
    manifest["parameter_accounting"]["formula_trainable_parameters"] = count
    manifest["source_candidate"] = "synthetic-reference-order-fixture"
    path = directory / "fixture.json"
    path.write_text(json.dumps(manifest))
    validate = trainer.validate_release_manifest

    def validate_fixture(path, release):
        return validate(path, release, expected_target_bytes=len(payload),
                        registry_path=registry, mixture_path=mixture,
                        approvals_path=approvals, review_packet_path=review)

    # Only synthetic fixture changes the test contract; production defaults remain strict.
    patch.setattr(trainer, "validate_release_manifest", validate_fixture)
    argv = ["train", "--corpus", str(corpus), "--corpus-manifest", str(release),
            "--model-manifest", str(path), "--device", "cpu", "--precision", "float32",
            "--threads", "1", "--token-budget", "128", "--sequence-length", "16",
            "--gradient-accumulation-steps", "2", "--activation-checkpoint-chunk-size", "4",
            "--checkpoint-every", "2", "--eval-batches", "1"]
    if selected:
        argv.append("--anc-reference-order-adjoint")
    patch.setattr(sys, "argv", argv)
    return trainer.parse_args()


def interrupt_worker(directory):
    with pytest.MonkeyPatch.context() as patch:
        args = setup_fixture(directory, patch, True)
        args.output_dir = directory / "interrupted"
        save = trainer._atomic_torch_save

        def exit_after_save(path, state):
            save(path, state)
            assert state["completed_steps"] == 2
            assert state["contract"]["adjoint"] == "reference_order_cpu_v1"
            os._exit(73)

        patch.setattr(trainer, "_atomic_torch_save", exit_after_save)
        trainer.run_training(args)


def test_opt_in_dry_and_invalid_configs(tmp_path, monkeypatch):
    args = setup_fixture(tmp_path, monkeypatch, True)
    report = trainer.dry_run(args)
    assert report["adjoint"] == "reference_order_cpu_v1"
    assert report["training_started"] is False
    _, candidate = trainer.load_model_candidate(args.model_manifest)
    args.anc_tree_adjoint = True
    with pytest.raises(ValueError, match="excludes"):
        trainer.dry_run(args)
    args.anc_tree_adjoint = False
    args.precision = "bfloat16"
    with pytest.raises(ValueError, match="CPU float32"):
        trainer.dry_run(args)
    args.precision = "float32"
    with pytest.raises(ValueError, match="CPU float32"):
        trainer._validate_reference_order_training(args, candidate, torch.device("cuda"))
    with pytest.raises(ValueError, match="requires ANC"):
        trainer._validate_reference_order_training(args, {"family":"linear_attention"}, torch.device("cpu"))
    with pytest.raises(ValueError, match="excludes"):
        trainer.build_training_model(candidate, activation_checkpoint_chunk_size=4,
                                     tree_adjoint=True, reference_order_adjoint=True)


def test_full_trainer_matched_and_process_resume(tmp_path, monkeypatch):
    args = setup_fixture(tmp_path, monkeypatch, True)
    args.output_dir = tmp_path / "reference-order"
    opt_report = trainer.run_training(args)
    filename = f"seed-{args.seed}-checkpoint.pt"
    opt = torch.load(args.output_dir / filename, weights_only=True)
    assert opt["contract"]["adjoint"] == "reference_order_cpu_v1"
    assert opt_report["model"]["architecture"]["backend"] == "reference_order_cpu_vjp"
    assert evaluator._bind_contract(
        opt, corpus_sha256=opt["contract"]["corpus_sha256"],
        manifest_sha256=opt["contract"]["model_manifest_sha256"],
        parameter_count=opt["parameter_count"], max_context=16,
    ) == (4, "reference_order_cpu_v1")
    wrong = dict(opt, contract=dict(opt["contract"], precision="bfloat16"))
    with pytest.raises(ValueError, match="reference-order CPU training precision"):
        evaluator._bind_contract(
            wrong, corpus_sha256=opt["contract"]["corpus_sha256"],
            manifest_sha256=opt["contract"]["model_manifest_sha256"],
            parameter_count=opt["parameter_count"], max_context=16,
        )

    # Same training entrypoint with legacy reference remains bitwise equal.
    args.anc_reference_order_adjoint = False
    args.output_dir = tmp_path / "serial"
    serial_report = trainer.run_training(args)
    serial = torch.load(args.output_dir / filename, weights_only=True)
    assert "adjoint" not in serial["contract"]
    for key in ("model_state_dict", "optimizer_state_dict", "torch_rng_state"):
        torch.testing.assert_close(opt[key], serial[key], rtol=0, atol=0)
    assert opt["train_rng_state"] == serial["train_rng_state"]
    assert opt["last_loss"] == serial["last_loss"]
    for key in ("validation", "test"):
        assert opt_report[key]["bits_per_byte"] == serial_report[key]["bits_per_byte"]

    # Hard process exit, not in-memory transfer. Resume will not replay step 1/2.
    worker = tmp_path / "worker"
    worker.mkdir()
    p = subprocess.run(
        [sys.executable, "-c",
         "import runpy,sys,pathlib;sys.path.insert(0,str(pathlib.Path(sys.argv[1]).parent));"
         "runpy.run_path(sys.argv[1])['interrupt_worker'](pathlib.Path(sys.argv[2]))",
         str(Path(__file__).resolve()), str(worker)],
        cwd=ROOT, timeout=90, check=False,
    )
    assert p.returncode == 73
    args.resume_from = worker / "interrupted" / filename
    args.output_dir = tmp_path / "incompatible"
    with pytest.raises(ValueError, match="checkpoint contract differs"):
        trainer.run_training(args)
    args.anc_reference_order_adjoint = True
    args.output_dir = tmp_path / "resume"
    resumed = trainer.run_training(args)
    actual = torch.load(args.output_dir / filename, weights_only=True)
    assert actual["completed_steps"] == 4
    assert actual["processed_tokens"] == 128
    assert actual["train_rng_state"] == opt["train_rng_state"]
    for key in ("model_state_dict", "optimizer_state_dict", "torch_rng_state"):
        torch.testing.assert_close(actual[key], opt[key], rtol=0, atol=0)
    for key in ("validation", "test"):
        assert resumed[key]["bits_per_byte"] == opt_report[key]["bits_per_byte"]
    args.resume_from = tmp_path / "serial" / filename
    with pytest.raises(ValueError, match="checkpoint contract differs"):
        trainer.run_training(args)
