from __future__ import annotations

import copy

import pytest
import torch
from torch.nn import functional as F

from agi_ai import anc_omega
from agi_ai.anc_omega import ANCOmegaModel


def _candidate() -> dict:
    return {
        "family": "anc_omega",
        "parameter_target": 7_552,
        "parameter_tolerance_pct": 0.0,
        "factors": {
            "recurrent_update": "grouped_tanh_exact",
            "position": "recurrent_order",
            "depth": 2,
            "context": 96,
            "hidden_width": 16,
            "group_dim": 4,
            "feed_forward_width": 32,
            "contraction_bound": 0.95,
        },
    }


@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("length", [1, 7, 17, 65])
@pytest.mark.parametrize("newton", [False, True])
@pytest.mark.parametrize("serial_backward", [False, True])
def test_full_model_tree_vjp_matches_serial_with_nonuniform_upstream(
    length: int, newton: bool, serial_backward: bool, certified: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare all parameter gradients under token-varying CE and state losses."""
    torch.set_num_threads(1)
    torch.manual_seed(10_000 + length + int(newton))
    serial = ANCOmegaModel(
        _candidate(), activation_checkpoint_chunk_size=None,
    ).double()
    parallel = copy.deepcopy(serial).use_tree_adjoint(
        True, newton=newton, serial_backward=serial_backward, certified=certified,
    )
    tokens = torch.randint(0, 256, (2, length))
    targets = torch.randint(0, 256, (2, length))
    token_weights = torch.linspace(0.2, 1.7, length, dtype=torch.float64)[None, :]

    accepted: list[bool] = []
    if newton:
        original = anc_omega.newton_states

        def tracked(*args, **kwargs):
            states, ok = original(*args, **kwargs)
            accepted.append(ok)
            return states, ok

        monkeypatch.setattr(anc_omega, "newton_states", tracked)

    serial_logits, serial_state = serial(tokens, return_state=True)
    serial_token_loss = F.cross_entropy(
        serial_logits.transpose(1, 2), targets, reduction="none",
    )
    serial_loss = (serial_token_loss * token_weights).mean()
    serial_loss = serial_loss + 0.013 * serial_state.layers[0].square().mean()
    serial_loss = serial_loss + 0.007 * serial_state.fast_memory[0].square().mean()
    serial_loss = serial_loss + 0.003 * serial_state.slow_memory[0].square().mean()
    serial_loss.backward()

    parallel_logits, parallel_state = parallel(tokens, return_state=True)
    parallel_token_loss = F.cross_entropy(
        parallel_logits.transpose(1, 2), targets, reduction="none",
    )
    parallel_loss = (parallel_token_loss * token_weights).mean()
    parallel_loss = parallel_loss + 0.013 * parallel_state.layers[0].square().mean()
    parallel_loss = parallel_loss + 0.007 * parallel_state.fast_memory[0].square().mean()
    parallel_loss = parallel_loss + 0.003 * parallel_state.slow_memory[0].square().mean()
    parallel_loss.backward()

    if newton:
        assert accepted and all(accepted), "Newton path silently fell back to serial"
    torch.testing.assert_close(parallel_logits, serial_logits, rtol=2e-8, atol=2e-9)
    torch.testing.assert_close(parallel_loss, serial_loss, rtol=2e-8, atol=2e-9)
    for stream_name in ("layers", "fast_memory", "slow_memory"):
        actual_stream = getattr(parallel_state, stream_name)
        expected_stream = getattr(serial_state, stream_name)
        for actual, expected in zip(actual_stream, expected_stream, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-9)

    max_abs_error = 0.0
    for (name, expected), (other, actual) in zip(
        serial.named_parameters(), parallel.named_parameters(), strict=True,
    ):
        assert name == other
        assert expected.grad is not None and actual.grad is not None
        assert torch.isfinite(actual.grad).all()
        max_abs_error = max(
            max_abs_error, float((actual.grad - expected.grad).abs().max()),
        )
        torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-6, atol=2e-8)
    assert max_abs_error < 2e-6


@pytest.mark.parametrize("length", [0, 1, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("newton", [False, True])
def test_serial_adjoint_input_weight_and_initial_gradients(length, dtype, newton):
    """Compare arbitrary upstream and final-state gradients, including empty inputs."""
    torch.manual_seed(170 + length)
    x = torch.randn(2, length, 3, 4, dtype=dtype, requires_grad=True)
    w = (torch.randn(3, 4, 4, dtype=dtype) * 0.05).requires_grad_()
    h0 = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
    upstream = torch.randn_like(x)
    final_upstream = torch.randn_like(h0)

    def gradients(scan):
        states, final = scan(x, w, h0)
        loss = (states * upstream).sum() + (final * final_upstream).sum()
        return states, final, torch.autograd.grad(loss, (x, w, h0), allow_unused=True)

    expected = gradients(anc_omega.grouped_tanh_scan)
    actual = gradients(lambda a, b, c: anc_omega.tree_adjoint_scan(
        a, b, c, newton=newton, serial_backward=True,
    ))
    for got, want in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    for got, want in zip(actual[2], expected[2], strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("seed", [17, 29, 43])
def test_certified_optimizer_96_steps(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    reference = ANCOmegaModel(_candidate(), activation_checkpoint_chunk_size=None).double()
    candidate = copy.deepcopy(reference).use_tree_adjoint(
        True, newton=True, certified=True)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (reference,candidate)]
    for step in range(96):
        tokens = torch.randint(0,256,(2,7))
        targets = torch.randint(0,256,(2,7))
        losses = []
        for model, optimizer in zip((reference,candidate),optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens)
            loss = F.cross_entropy(logits.reshape(-1,256),targets.flatten())
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        torch.testing.assert_close(losses[0],losses[1],rtol=0,atol=1e-9)
        for a,b in zip(reference.parameters(),candidate.parameters(),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=1e-9)


@pytest.mark.parametrize("seed", [17,29,43])
@pytest.mark.parametrize("length", [7,33])
def test_unified_native_memory_certified(seed,length):
    from agi_ai.anc_scalable import ScalableANC
    torch.manual_seed(seed)
    baseline = ScalableANC(16,2,4,4).double()
    candidate = copy.deepcopy(baseline).use_certified_adjoint().use_memory_backend("chunked",4)
    tokens = torch.randint(0,256,(2,length))
    targets = torch.randint(0,256,(2,length))
    expected,_ = baseline(tokens)
    actual,_ = candidate(tokens)
    torch.testing.assert_close(actual,expected,rtol=0,atol=1e-9)
    for logits in (expected,actual):
        F.cross_entropy(logits.reshape(-1,256),targets.flatten()).backward()
    for a,b in zip(baseline.parameters(),candidate.parameters(),strict=True):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=1e-9)
    with torch.no_grad():
        first,state = candidate(tokens[:,:3])
        second,_ = candidate(tokens[:,3:],state)
        torch.testing.assert_close(torch.cat((first,second),1),actual,rtol=0,atol=1e-9)
