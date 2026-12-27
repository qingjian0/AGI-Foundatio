import torch

from agi_ai.anc_split_retention import SplitRetentionMemory
from agi_ai.anc_stable_memory import StableMemory


def test_split_streaming_and_gradients():
    torch.manual_seed(17)
    m = SplitRetentionMemory(16, 8, 8).double()
    m.initialize_retention(2, 512)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in StableMemory(16, 8, 8).parameters())
    x = torch.randn(2, 19, 16, dtype=torch.float64, requires_grad=True)
    y, s = m(x)
    a, state = m(x[:, :7])
    b, state = m(x[:, 7:], state)
    torch.testing.assert_close(y, torch.cat((a, b), dim=1), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(s, state, atol=1e-10, rtol=1e-10)
    params = (x, *m.parameters())
    g1 = torch.autograd.grad(y.square().sum()+s.square().sum(), params)
    g2 = torch.autograd.grad(a.square().sum()+b.square().sum()+state.square().sum(), params)
    for u, v in zip(g1, g2, strict=True):
        assert torch.isfinite(u).all()
        torch.testing.assert_close(u, v, atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    test_split_streaming_and_gradients()
    print("split retention parameter, streaming and gradient contracts passed")
