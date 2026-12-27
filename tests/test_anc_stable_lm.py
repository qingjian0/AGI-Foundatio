"""Unified stable-memory language model contract."""
import pytest

torch = pytest.importorskip("torch")


def test_stable_lm_training_and_streaming():
    from scripts.anc_tree_lm import ANCTaskAdapter

    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        model = ANCTaskAdapter(stable_memory=True)
        tokens = torch.randint(0, 256, (2, 12))
        logits, state = model(tokens)
        assert logits.shape == (2, 12, 256)
        assert state[1].shape == (2, 8, 8)
        pieces = []
        carried = None
        for chunk in tokens.split(3, dim=1):
            y, carried = model(chunk, carried)
            pieces.append(y)
        torch.testing.assert_close(torch.cat(pieces, dim=1), logits)
        for a, b in zip(carried, state, strict=True):
            torch.testing.assert_close(a, b)
        altered = tokens.clone()
        altered[:, 6:] = (altered[:, 6:] + 1) % 256
        torch.testing.assert_close(model(altered)[0][:, :6], logits[:, :6])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256), tokens[:, 1:].reshape(-1))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
        before = model.model.memory.project.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, model.model.memory.project.weight)


def test_readout_projection_once():
    from scripts.anc_tree_lm import LM, AffineControlLM, IntegralCIMLM, StableMemoryLM

    for cls in (LM, IntegralCIMLM, AffineControlLM, StableMemoryLM):
        model = cls().double()
        calls = []
        hook = model.head.register_forward_hook(lambda *args, calls=calls: calls.append(1))
        try:
            for length in (0, 1, 12):
                calls.clear()
                tokens = torch.randint(0, 256, (length, 2))
                logits, _, _, _ = model(tokens, False)
                assert logits.shape == (length, 2, 256)
                assert len(calls) == 1
        finally:
            hook.remove()
