"""Scalable ANC integration contracts with native memory."""
import torch

from agi_ai.anc_scalable import ScalableANC


def test_scalable_streaming_and_training():
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        for memory_dim in (0, 8):
            model = ScalableANC(width=32, layers=2, group_dim=8,
                                memory_dim=memory_dim)
            ids = torch.randint(256, (2, 12))
            full, _ = model(ids)
            left, state = model(ids[:, :5])
            right, _ = model(ids[:, 5:], state)
            torch.testing.assert_close(torch.cat((left, right), dim=1), full,
                                       atol=1e-5, rtol=1e-5)
            changed = ids.clone()
            changed[:, 6:] = (changed[:, 6:] + 1) % 256
            altered, _ = model(changed)
            torch.testing.assert_close(full[:, :6], altered[:, :6])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            loss = torch.nn.functional.cross_entropy(
                full[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.parameters())
            before = model.embed.weight.detach().clone()
            optimizer.step()
            assert not torch.equal(before, model.embed.weight)
