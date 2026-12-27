"""Stable direct mixture objective for tokenwise recurrent depth.
Logits: [..., depth, vocab]; halt logits: [..., depth-1].
"""
import torch
import torch.nn.functional as F


def objective(logits, halt, target, cost=0.001):
    if logits.shape[:-2] != target.shape:
        raise ValueError("target shape mismatch")
    if halt.shape != logits.shape[:-2] + (logits.size(-2)-1,):
        raise ValueError("halt shape mismatch")
    logits = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    halt = halt.to(logits.dtype)
    survival = F.logsigmoid(-halt)
    prefix = torch.cat([torch.zeros_like(logits[..., :1, 0]), survival.cumsum(-1)], -1)
    logw = prefix + torch.cat([F.logsigmoid(halt), torch.zeros_like(prefix[..., :1])], -1)
    logp = logits.log_softmax(-1).gather(-1, target[..., None, None].expand(*logits.shape[:-1], 1)).squeeze(-1)
    nll = -torch.logsumexp(logw + logp, -1)
    depth = (logw.exp() * torch.arange(1, logits.size(-2)+1, device=logits.device)).sum(-1)
    return (nll + cost * depth).mean(), nll.mean(), depth.mean()


def smoke():
    torch.set_num_threads(1)
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        for d in (1, 4, 16):
            x = torch.randn(8, d, 32, dtype=torch.float64, requires_grad=True)
            h = torch.randn(8, d-1, dtype=x.dtype, requires_grad=True)
            y = torch.randint(32, (8,))
            loss, nll, _depth = objective(x, h, y)
            g = h.sigmoid()
            p = torch.cat([torch.ones(8, 1, dtype=x.dtype), (1-g).cumprod(-1)], -1)
            w = p * torch.cat([g, torch.ones(8, 1, dtype=x.dtype)], -1)
            probs = x.softmax(-1)[torch.arange(8)[:, None], torch.arange(d), y[:, None]]
            torch.testing.assert_close(nll, -(w*probs).sum(-1).log().mean())
            torch.testing.assert_close(w.sum(-1), torch.ones(8, dtype=x.dtype))
            loss.backward()
            assert x.grad.isfinite().all()
            assert h.grad.isfinite().all()
            print({"seed": seed, "depth": d, "passed": True})


if __name__ == "__main__":
    smoke()
