"""ANC-Omega model/trainer contract tests; synthetic fixtures are not pretraining."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from agi_ai.anc_omega import (
    ANCOmegaModel,
    bounded_recurrent_weight,
    grouped_tanh_scan,
    multiscale_memory_scan,
)
from scripts import train_agi_100m_linear_attention as trainer

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json"


def tiny_manifest():
    manifest, _ = trainer.load_model_candidate(MANIFEST)
    manifest["architecture"].update(
        hidden_width=16, group_dim=4, feed_forward_width=32,
        layer_count=2, context_length=32,
    )
    manifest["target_trainable_parameters"] = 7_552
    manifest["parameter_accounting"]["formula_trainable_parameters"] = 7_552
    return manifest


def tiny_candidate(tmp_path):
    path = tmp_path / "anc-tiny.json"
    path.write_text(json.dumps(tiny_manifest()), encoding="utf-8")
    return path, trainer.load_model_candidate(path)[1]


def test_manifest_formula_and_factory_on_meta():
    manifest, candidate = trainer.load_model_candidate(MANIFEST)
    with torch.device("meta"):
        model = trainer.build_training_model(candidate, activation_checkpoint_chunk_size=64)
    assert isinstance(model, ANCOmegaModel)
    assert model.count_parameters() == 99_807_776
    assert model.count_parameters() == manifest["parameter_accounting"]["formula_trainable_parameters"]
    report = model.parameter_manifest()
    assert report["runtime_state_elements_per_sequence"] == 24_384
    assert report["runtime_state_breakdown"] == {
        "recurrent_elements": 8_128,
        "fast_memory_elements": 8_128,
        "slow_memory_elements": 8_128,
        "total_elements": 24_384,
    }
    assert report["multi_timescale_memory"]["trainable_parameters"] == 0
    assert report["certified_parallel_backend_enabled"] is False
    assert report["solution"]["backend"] == "torch_serial"


def test_scan_contraction_and_autograd():
    torch.manual_seed(17)
    x = torch.randn(1, 5, 2, 3, dtype=torch.float64, requires_grad=True)
    w = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    h0 = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
    capped = bounded_recurrent_weight(w, 0.95)
    assert float(capped.detach().abs().sum(-1).max()) <= 0.95 + 1e-12
    h, state = grouped_tanh_scan(x, capped, h0)
    previous = h0
    reference = []
    for t in range(x.size(1)):
        previous = torch.tanh(x[:, t] + (capped @ previous.unsqueeze(-1)).squeeze(-1))
        reference.append(previous)
    torch.testing.assert_close(h, torch.stack(reference, dim=1))
    torch.testing.assert_close(state, previous)
    assert not bool((h.detach().abs() > 1).any())
    assert torch.autograd.gradcheck(grouped_tanh_scan, (x, w, h0))


def test_exact_torch_operator_against_certified_numpy_oracle():
    """One mathematical operator: shared W PyTorch vs time-varying NumPy oracle."""
    np = pytest.importorskip("numpy")
    from scripts.anc_certified_scan import adjoint, serial, serial_grad, solve

    torch.manual_seed(53)
    batch, length, groups, dim = 2, 13, 3, 4
    x = torch.randn(batch, length, groups, dim, dtype=torch.float64, requires_grad=True)
    raw = torch.randn(groups, dim, dim, dtype=torch.float64)
    w = bounded_recurrent_weight(raw, 0.85).detach().requires_grad_(True)
    h0 = torch.randn(batch, groups, dim, dtype=torch.float64, requires_grad=True)
    h, _ = grouped_tanh_scan(x, w, h0)
    upstream = torch.randn_like(h)
    (h * upstream).sum().backward()

    xn = x.detach().transpose(0, 1).numpy()
    wn = np.broadcast_to(w.detach().numpy(), (length, batch, groups, dim, dim))
    h0n = h0.detach().numpy()
    gn = upstream.transpose(0, 1).numpy()
    exact = serial(xn, wn, h0n)
    dx, dw, dh0 = serial_grad(exact, wn, h0n, gn)
    np.testing.assert_allclose(h.detach().transpose(0, 1).numpy(), exact, rtol=0, atol=1e-12)
    np.testing.assert_allclose(x.grad.transpose(0, 1).numpy(), dx, rtol=0, atol=1e-12)
    np.testing.assert_allclose(w.grad.numpy(), dw.sum(axis=(0, 1)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(h0.grad.numpy(), dh0, rtol=0, atol=1e-12)

    result = solve(xn, wn, h0n)
    vjp = adjoint(xn, wn, h0n, gn, result)
    np.testing.assert_allclose(result.h, exact, rtol=0, atol=1.02e-10)
    np.testing.assert_allclose(vjp.dx, dx, rtol=0, atol=1.002e-8)
    np.testing.assert_allclose(vjp.dw, dw, rtol=0, atol=1.002e-8)
    np.testing.assert_allclose(vjp.dh0, dh0, rtol=0, atol=1.002e-8)


def test_multiscale_memory_scan_exact_streaming_and_gradients():
    torch.manual_seed(71)
    states = torch.randn(2, 11, 3, 4, dtype=torch.double, requires_grad=True)
    fast0 = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    slow0 = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    fast, slow, fast_last, slow_last = multiscale_memory_scan(states, fast0, slow0)

    expected_fast = []
    expected_slow = []
    fast_ref, slow_ref = fast0, slow0
    for token in states.unbind(1):
        fast_ref = 0.90 * fast_ref + 0.10 * token
        slow_ref = 0.99 * slow_ref + 0.01 * token
        expected_fast.append(fast_ref)
        expected_slow.append(slow_ref)
    torch.testing.assert_close(fast, torch.stack(expected_fast, dim=1))
    torch.testing.assert_close(slow, torch.stack(expected_slow, dim=1))
    torch.testing.assert_close(fast_last, fast_ref)
    torch.testing.assert_close(slow_last, slow_ref)

    first = multiscale_memory_scan(states[:, :4], fast0, slow0)
    second = multiscale_memory_scan(states[:, 4:], first[2], first[3])
    torch.testing.assert_close(torch.cat((first[0], second[0]), dim=1), fast)
    torch.testing.assert_close(torch.cat((first[1], second[1]), dim=1), slow)
    torch.testing.assert_close(second[2], fast_last)
    torch.testing.assert_close(second[3], slow_last)
    assert torch.autograd.gradcheck(
        multiscale_memory_scan, (states, fast0, slow0), eps=1e-6, atol=1e-5,
    )


@pytest.mark.parametrize("chunk", [1, 3, 8, 16])
def test_model_causality_and_streaming(tmp_path, chunk):
    _, candidate = tiny_candidate(tmp_path)
    torch.manual_seed(23)
    model = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=5).eval().double()
    x = torch.randint(0, 256, (2, 17))
    with torch.no_grad():
        ref, final_state = model(x, return_state=True)
        prefix = model(x[:, :7])
        torch.testing.assert_close(ref[:, :7], prefix, rtol=1e-10, atol=1e-10)
        state = None
        outputs = []
        for tokens in x.split(chunk, dim=1):
            logits, state = model(tokens, state, return_state=True)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, dim=1), ref, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(state.layers, final_state.layers, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(state.fast_memory, final_state.fast_memory, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        for actual, expected in zip(state.slow_memory, final_state.slow_memory, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        empty, unchanged = model(x[:, :0], state, return_state=True)
        assert empty.shape == (2, 0, 256)
        for actual, expected in zip(unchanged.layers, state.layers, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(unchanged.fast_memory, state.fast_memory, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(unchanged.slow_memory, state.slow_memory, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_checkpointed_chunk_gradients_and_optimizer(tmp_path):
    _, candidate = tiny_candidate(tmp_path)
    torch.manual_seed(29)
    full = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=None).double()
    streamed = copy.deepcopy(full)
    streamed.activation_checkpoint_chunk_size = 3
    x = torch.randint(0, 256, (2, 14))
    target = torch.randint(0, 256, (2, 14))
    logits = full(x)
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    loss.backward()
    state = None
    parts = []
    for tokens in x.split(5, dim=1):
        y, state = streamed(tokens, state, return_state=True)
        parts.append(y)
    joined = torch.cat(parts, dim=1)
    torch.testing.assert_close(joined, logits, rtol=1e-9, atol=1e-9)
    loss2 = F.cross_entropy(joined.flatten(0, 1), target.flatten())
    loss2.backward()
    for (name, expected), (other, actual) in zip(
        full.named_parameters(), streamed.named_parameters(), strict=True,
    ):
        assert name == other
        assert expected.grad is not None and actual.grad is not None
        assert torch.isfinite(actual.grad).all()
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-8, atol=1e-9)
    recurrent = streamed.blocks[0].recurrent_weight
    original = recurrent.detach().clone()
    assert recurrent.grad.abs().sum() > 0
    torch.optim.AdamW(streamed.parameters(), lr=1e-3).step()
    assert not torch.equal(recurrent.detach(), original)
    assert all(torch.isfinite(p).all() for p in streamed.parameters())


@pytest.mark.parametrize("adjoint", ["autograd", "tree", "serial"])
def test_production_trainer_resume_anc_fixture(tmp_path, monkeypatch, adjoint):
    """The actual trainer path; only corpus approval validation is mocked in this test."""
    torch.set_num_threads(1)
    corpus = tmp_path / "synthetic.bin"
    corpus.write_bytes(bytes(range(256)) * 32)
    manifest_path, _ = tiny_candidate(tmp_path)
    monkeypatch.setattr(trainer, "validate_release_manifest", lambda *_: {
        "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "actual_bytes": corpus.stat().st_size,
        "release_manifest_path_label": "synthetic-test-only",
        "source_approvals": [],
    })
    monkeypatch.setattr(sys, "argv", [
        "train", "--device", "cpu", "--threads", "1", "--corpus", str(corpus),
        "--corpus-manifest", "synthetic", "--model-manifest", str(manifest_path),
        "--activation-checkpoint-chunk-size", "3",
        "--sequence-length", "8", "--gradient-accumulation-steps", "2",
        "--token-budget", "64", "--checkpoint-every", "2", "--eval-batches", "1",
    ])
    if adjoint != "autograd":
        sys.argv.append(f"--anc-{adjoint}-adjoint")
    args = trainer.parse_args()
    args.output_dir = tmp_path / "continuous"
    expected_report = trainer.run_training(args)
    filename = f"seed-{args.seed}-checkpoint.pt"
    expected = torch.load(args.output_dir / filename, weights_only=False)
    assert expected["schema_version"] == "agi-100m-anc-omega-checkpoint-v1"
    assert expected["contract"]["model_family"] == "anc_omega"
    assert expected["contract"].get("adjoint") == (
        None if adjoint == "autograd" else f"{adjoint}_v1"
    )
    assert expected["completed_steps"] == 4
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        trainer.validate_checkpoint_contract(expected, expected["contract"], 4)
    args.output_dir = tmp_path / "interrupted"
    save = trainer._atomic_torch_save

    class Interrupted(Exception):
        pass

    def stop_after_save(path, state):
        save(path, state)
        assert state["completed_steps"] == 2
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_atomic_torch_save", stop_after_save)
        with pytest.raises(Interrupted):
            trainer.run_training(args)

    args.resume_from = args.output_dir / filename
    args.output_dir = tmp_path / "resumed"
    args.anc_serial_adjoint = adjoint != "serial"
    with pytest.raises(ValueError, match="contract"):
        trainer.run_training(args)
    args.anc_serial_adjoint = adjoint == "serial"
    actual_report = trainer.run_training(args)
    actual = torch.load(args.output_dir / filename, weights_only=False)
    assert actual["completed_steps"] == 4
    assert actual["processed_tokens"] == expected["processed_tokens"] == 64
    assert actual["train_rng_state"] == expected["train_rng_state"]
    for key in ("model_state_dict", "optimizer_state_dict", "torch_rng_state"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual_report["schema_version"] == "agi-100m-anc-omega-training-run-v1"
    for key in ("validation", "test"):
        assert actual_report[key]["bits_per_byte"] == expected_report[key]["bits_per_byte"]


def test_repository_document_training_smoke(tmp_path):
    """Real repository prose, separate held-out document, not the formal release."""
    torch.set_num_threads(1)
    train_bytes = (ROOT / "README.md").read_bytes()
    test_bytes = (ROOT / "docs/anc-certified-scan.md").read_bytes()
    assert len(train_bytes) >= 512 and len(test_bytes) >= 512
    assert train_bytes != test_bytes
    sequence = 32
    batch_size = 2
    updates = 12

    def batches(raw, seed, count):
        data = torch.tensor(list(raw), dtype=torch.long)
        generator = torch.Generator().manual_seed(seed)
        starts = torch.randint(len(data) - sequence, (count, batch_size), generator=generator)
        indices = starts[..., None] + torch.arange(sequence + 1)
        z = data[indices]
        return list(zip(z[..., :-1].unbind(), z[..., 1:].unbind(), strict=True))

    train = batches(train_bytes, 17, updates)
    heldout = batches(test_bytes, 29, 8)
    _, anc = tiny_candidate(tmp_path)
    baseline = {
        "family": "linear_attention",
        "parameter_target": 7_560,
        "parameter_tolerance_pct": 0.0,
        "factors": {
            "kernel_map": "elu_plus_one",
            "recurrent_update": "additive_accumulator",
            "position": "none",
            "feature_dim": 2,
            "depth": 2,
            "context": sequence,
        },
    }

    def bpb(model):
        model.eval()
        with torch.no_grad():
            loss = sum(float(F.cross_entropy(
                model(x).reshape(-1, 256), y.reshape(-1),
            )) for x, y in heldout)
        return loss / len(heldout) / math.log(2)

    report = {
        "evidence_scope": "repository_document_smoke_not_formal_release",
        "train_document": "README.md",
        "heldout_document": "docs/anc-certified-scan.md",
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "heldout_sha256": hashlib.sha256(test_bytes).hexdigest(),
        "train_bytes": len(train_bytes),
        "heldout_bytes": len(test_bytes),
        "seed": 43,
        "tokens_per_arm": updates * sequence * batch_size,
        "arms": {},
    }
    for candidate in (baseline, anc):
        torch.manual_seed(43)
        model = trainer.build_training_model(candidate, activation_checkpoint_chunk_size=8)
        initial_bpb = bpb(model)
        model.train()
        optimizer = trainer.optimizer_for(model, 3e-3, 0.1)
        t0 = time.perf_counter()
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        elapsed = time.perf_counter() - t0
        final_bpb = bpb(model)
        assert math.isfinite(initial_bpb) and math.isfinite(final_bpb)
        report["arms"][candidate["family"]] = {
            "parameters": model.count_parameters(),
            "initial_heldout_bpb": initial_bpb,
            "final_heldout_bpb": final_bpb,
            "elapsed_seconds": elapsed,
            "tokens_per_second": updates * sequence * batch_size / elapsed,
        }
    print(json.dumps(report, sort_keys=True), flush=True)


@pytest.mark.skipif(
    os.environ.get("ANC_FULL_SIZE_SMOKE") != "1",
    reason="opt-in 100M CPU optimizer smoke; requires multi-GB RAM",
)
@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("windows,seed", [(1, 47), (16, 47), (16, 17), (16, 29)])
def test_full_size_anc_repository_document_step(warmup, windows, seed):
    """Actually allocate 100M weights and update them; no formal release claim."""
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    _, candidate = trainer.load_model_candidate(MANIFEST)
    raw = (ROOT / "README.md").read_bytes()
    heldout = (ROOT / "docs/anc-certified-scan.md").read_bytes()
    # Fixed real-document offsets and separate held-out document.
    source = torch.tensor([list(raw[i:i+9]) for i in range(128, 128 + 128*windows, 128)])
    evaluation = torch.tensor(list(heldout[128:137]), dtype=torch.long)[None]
    assert source.shape == (windows, 9) and evaluation.shape == (1, 9)
    panel = torch.tensor([list(heldout[i:i+9]) for i in range(128, 2176, 128)])
    model = trainer.build_training_model(candidate, activation_checkpoint_chunk_size=4)
    assert model.count_parameters() == 99_807_776
    # Same optimizer grouping and scheduler as the proposed 4,883-step pilot.
    lr = trainer.scheduled_learning_rate(0, 4883, 1e-4, 0.02 if warmup else 0.0)
    optimizer = trainer.optimizer_for(model, lr, 0.1)

    def heldout_bpb(batch=evaluation):
        model.eval()
        with torch.no_grad():
            logits = model(batch[:, :-1])
            return float(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
                         / math.log(2))

    before = heldout_bpb()
    panel_before = heldout_bpb(panel)
    model.train()
    recurrent = model.blocks[0].recurrent_weight
    previous = recurrent.detach().clone()
    start = time.perf_counter()
    loss = F.cross_entropy(model(source[:, :-1]).flatten(0, 1), source[:, 1:].flatten())
    assert torch.isfinite(loss)
    loss.backward()
    assert recurrent.grad is not None and recurrent.grad.abs().sum() > 0
    assert all(p.grad is not None for p in model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    elapsed = time.perf_counter() - start
    assert not torch.equal(previous, recurrent)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    after = heldout_bpb()
    trajectory = [panel_before, heldout_bpb(panel)]
    # Interleave adjacent disjoint 9-byte windows within each 128-byte stripe.
    # Same 16 stripes and same update order for every initialization and arm.
    steps = 8 if windows == 16 else 1
    for step in range(1, steps):
        offsets = range(128 + 9*step, 2176 + 9*step, 128)
        batch = torch.tensor([list(raw[i:i+9]) for i in offsets])
        assert batch.shape == (16, 9)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = trainer.scheduled_learning_rate(
                step, 4883, 1e-4, 0.02 if warmup else 0.0,
            )
        step_loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        assert torch.isfinite(step_loss)
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        trajectory.append(heldout_bpb(panel))
    assert all(math.isfinite(v) for v in trajectory)
    print("ANC_TRAJECTORY", json.dumps({
        "seed": seed, "windows": windows, "warmup": warmup, "panel_bpb": trajectory,
        "total_bytes": steps * windows * 8,
    }), flush=True)
    assert math.isfinite(before) and math.isfinite(after)
    print(json.dumps({
        "evidence_scope": "full_size_100m_cpu_one_step_not_formal_release",
        "parameters": model.count_parameters(),
        "processed_tokens": source[:, 1:].numel(),
        "warmup": warmup,
        "first_lr": lr,
        "panel_initial_bpb": panel_before,
        "panel_final_bpb": trajectory[1],
        "train_loss_nats": float(loss.detach()),
        "heldout_initial_bpb": before,
        "heldout_final_bpb": after,
        "gradient_norm_before_clip": float(norm),
        "elapsed_seconds": elapsed,
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "train_sha256": hashlib.sha256(raw).hexdigest(),
        "heldout_sha256": hashlib.sha256(heldout).hexdigest(),
    }, sort_keys=True), flush=True)


def test_cloud_entry_notebook_compiles_and_defaults_to_anc():
    notebook = json.loads(
        (ROOT / "notebooks/agi100m_phone_cloud_training.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert len({c["id"] for c in cells}) == len(cells)
    code = []
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, cell["id"], "exec")
            code.append(source)
    assert any('MODEL_FAMILY = "anc_omega"' in source for source in code)
    assert any("validate_release_manifest" in source for source in code)
    assert any('"status": "blocked_external_eval_not_configured"' in source for source in code)
    assert any('capability_status["status"] = "blocked_external_eval_not_verified"' in source for source in code)
    assert any('capability_status["status"] = "completed_external_byte_scoring"' in source for source in code)


@pytest.mark.parametrize("length", [0, 1, 2, 7, 16, 33])
def test_tree_vjp(length):
    from agi_ai.anc_omega import tree_adjoint_scan

    torch.manual_seed(79)
    x = torch.randn(2, length, 3, 4, dtype=torch.double, requires_grad=True)
    w = (torch.randn(3, 4, 4, dtype=torch.double) * .2).requires_grad_()
    h0 = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    grads = (torch.randn_like(x), torch.randn_like(h0))
    results = []
    for scan in (grouped_tanh_scan, tree_adjoint_scan):
        out = scan(x, w, h0)
        results.append(torch.autograd.grad(out, (x, w, h0), grads, allow_unused=True))
    torch.testing.assert_close(*results, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("newton", [False, True])
def test_tree_document_training(tmp_path, newton):
    torch.set_num_threads(1)
    torch.manual_seed(79)
    _, candidate = tiny_candidate(tmp_path)
    original = ANCOmegaModel(candidate, activation_checkpoint_chunk_size=31).double()
    raw = (ROOT / "README.md").read_bytes()
    tokens = torch.tensor(list(raw[:1028])).reshape(4, 257)
    references = []
    for tree in (False, True):
        model = copy.deepcopy(original).use_tree_adjoint(tree, newton=newton)
        opt = trainer.optimizer_for(model, 1e-4, 0.1)
        elapsed = []
        for step, row in enumerate(tokens):
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(row[None, :-1])
            loss = F.cross_entropy(logits[0], row[1:])
            loss.backward()
            grads = torch.cat([p.grad.flatten() for p in model.parameters()])
            opt.step()
            elapsed.append(time.perf_counter() - start)
            result = (logits.detach(), loss.detach(), grads, copy.deepcopy(model.state_dict()))
            if tree:
                torch.testing.assert_close(result, references[step], atol=1e-9, rtol=1e-8)
            else:
                references.append(result)
        print("TREE_TIMING", newton, tree, elapsed, float(loss.detach()))


@pytest.mark.skipif(os.environ.get("ANC_FULL_SIZE_SMOKE") != "1", reason="full-size CPU")
@pytest.mark.parametrize("newton", [False, True])
def test_full_anc_paired_backend_training(monkeypatch, newton):
    """Alternate execution order; exclude checks and first-step allocation from timing."""
    torch.set_num_threads(2)
    _, candidate = trainer.load_model_candidate(MANIFEST)
    raw = (ROOT / "README.md").read_bytes()
    import agi_ai.anc_omega as anc

    solve = anc.newton_states
    counts = {"forward": [0, 0], "recompute": [0, 0]}
    phase = "forward"

    def measured(*args, **kwargs):
        states, accepted = solve(*args, **kwargs)
        counts[phase][int(accepted)] += 1
        return states, accepted

    monkeypatch.setattr(anc, "newton_states", measured)
    batches = torch.tensor(list(raw[:645])).reshape(5, 129)
    models, optimizers = [], []
    for tree in (False, True):
        torch.manual_seed(47)
        model = trainer.build_training_model(
            candidate, activation_checkpoint_chunk_size=64, tree_adjoint=tree or newton,
            newton=newton and tree,
        )
        models.append(model)
        optimizers.append(trainer.optimizer_for(model, 1e-6, 0.1))
    seconds = [[], []]
    for step, row in enumerate(batches):
        outputs = {}
        for i in ((0, 1) if step % 2 == 0 else (1, 0)):
            model, opt = models[i], optimizers[i]
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            phase = "forward"
            logits = model(row[None, :-1])
            loss = F.cross_entropy(logits[0], row[1:])
            phase = "recompute"
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step:
                seconds[i].append(time.perf_counter() - start)
            outputs[i] = (loss.detach(), norm.detach(), logits.detach())
        delta = float((outputs[0][2] - outputs[1][2]).abs().max())
        print("ANC_PAIR", newton, counts, step, [float(outputs[i][0]) for i in range(2)], delta, seconds)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-3, atol=1e-3)
    assert sum(counts["forward"]) == (40 if newton else 0)
    if newton:
        assert counts["forward"][1] > 0
    for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_newton_accept_and_replay(dtype):
    from agi_ai.anc_omega import newton_states

    torch.manual_seed(37)
    x = torch.randn(2, 33, 3, 4, dtype=dtype)
    h0 = torch.randn_like(x[:, 0])
    w = bounded_recurrent_weight(torch.randn(3, 4, 4, dtype=dtype), 0.65)
    exact = grouped_tanh_scan(x, w, h0)[0]
    approx, ok = newton_states(x, w, h0)
    assert ok
    torch.testing.assert_close(approx, exact, atol=1e-5 if dtype == torch.float32 else 1e-11, rtol=0)
    for weight, budget in ((w, 0), (w * 3, 2)):
        replay, ok = newton_states(x, weight, h0, budget)
        assert not ok
        torch.testing.assert_close(replay, grouped_tanh_scan(x, weight, h0)[0], atol=0, rtol=0)


@pytest.mark.skipif(
    os.environ.get("ANC_FULL_SIZE_SMOKE") != "1",
    reason="opt-in full-size 100M production-trainer smoke; requires multi-GB RAM",
)
def test_full_size_anc_production_trainer_checkpoint_smoke(tmp_path, monkeypatch):
    """Exercise the full trainer and AdamW checkpoint path on synthetic bytes.

    Source approval is deliberately replaced only inside this isolated test.
    The generated report must keep formal_training_run=false.
    """
    torch.set_num_threads(1)
    torch.manual_seed(20261220)
    corpus = tmp_path / "synthetic-ci-corpus.bin"
    corpus.write_bytes(bytes(range(256)) * 128)
    corpus_hash = hashlib.sha256(corpus.read_bytes()).hexdigest()
    release = {
        "status": "synthetic_test_fixture",
        "sha256": corpus_hash,
        "actual_bytes": corpus.stat().st_size,
        "release_manifest_path_label": "synthetic-ci-only.json",
        "source_approvals": [],
    }
    monkeypatch.setattr(trainer, "validate_release_manifest", lambda *_: release)

    output_dir = tmp_path / "anc-full-size-trainer-smoke"
    monkeypatch.setattr(sys, "argv", [
        "train_anc_100m",
        "--device", "cpu",
        "--threads", "1",
        "--corpus", str(corpus),
        "--corpus-manifest", str(tmp_path / "synthetic-release.json"),
        "--model-manifest", str(MANIFEST),
        "--output-dir", str(output_dir),
        "--token-budget", "8",
        "--batch-size", "1",
        "--sequence-length", "8",
        "--gradient-accumulation-steps", "1",
        "--activation-checkpoint-chunk-size", "4",
        "--checkpoint-every", "1",
        "--eval-batches", "1",
        "--seed", "37",
    ])
    args = trainer.parse_args()
    report = trainer.run_training(args)

    checkpoint_path = output_dir / "seed-37-checkpoint.pt"
    report_path = output_dir / "seed-37-report.json"
    assert checkpoint_path.is_file()
    assert report_path.is_file()
    assert checkpoint_path.stat().st_size > 99_807_776 * 4
    persisted_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "completed"
    assert report["model"]["family"] == "anc_omega"
    assert report["model"]["trainable_parameters"] == 99_807_776
    assert report["corpus"]["source_approvals"] == []
    assert report["training_release_status"] == "synthetic_test_fixture"
    assert report["formal_training_run"] is False
    assert persisted_report["formal_training_run"] is False
    assert report["training"]["optimizer_steps"] == 1
    assert report["training"]["tokens_processed"] == 8
    assert report["training"]["device"] == "cpu"
    assert math.isfinite(report["training"]["last_training_loss_nats_per_byte"])
    assert math.isfinite(report["validation"]["bits_per_byte"])
    assert math.isfinite(report["test"]["bits_per_byte"])
    assert report["validation"]["tokens_evaluated"] == 8
    assert report["test"]["tokens_evaluated"] == 8
    assert report["training"]["peak_rss_bytes"] > 0

    print(json.dumps({
        "evidence_scope": "full_size_synthetic_corpus_production_trainer_smoke_not_pretraining",
        "model_family": report["model"]["family"],
        "parameters": report["model"]["trainable_parameters"],
        "optimizer_steps": report["training"]["optimizer_steps"],
        "processed_tokens": report["training"]["tokens_processed"],
        "training_loss_nats_per_byte": report["training"]["last_training_loss_nats_per_byte"],
        "validation_bits_per_byte": report["validation"]["bits_per_byte"],
        "test_bits_per_byte": report["test"]["bits_per_byte"],
        "elapsed_seconds": report["training"]["elapsed_seconds"],
        "peak_rss_bytes": report["training"]["peak_rss_bytes"],
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "formal_training_run": report["formal_training_run"],
    }, sort_keys=True), flush=True)
