"""Grouped tanh recurrence, first order only. CPU FP64 reference."""
import torch

try:
    from anc_torch_adjoint_contract import reference
except ModuleNotFoundError:
    from scripts.anc_torch_adjoint_contract import reference


def mv(a, v):
    return (a @ v.unsqueeze(-1)).squeeze(-1)


def scan(a, b, init):
    # Pair neighboring transforms. Restore even indices from odd prefixes.
    if len(b) == 0:
        return b.clone()
    if len(b) == 1:
        return b + mv(a, init)
    right = a[1::2]
    left = slice(0, 2 * len(right), 2)
    odd = scan(right @ a[left], b[1::2] + mv(right, b[left]), init)
    out = torch.empty_like(b)
    out[1::2] = odd
    prev = torch.cat((init[None], odd))[:len(b[::2])]
    out[::2] = b[::2] + mv(a[::2], prev)
    return out


class Tree(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, h0, budget):
        if x.dtype != torch.float64 or w.dtype != x.dtype or h0.dtype != x.dtype:
            raise ValueError("FP64 required")
        if not len(x) or w.shape != x.shape + (x.shape[-1],) or h0.shape != x.shape[1:]:
            raise ValueError("invalid shapes")
        h = x.tanh()
        zero = torch.zeros_like(h0)
        for _ in range(budget):
            f = (x + mv(w, torch.cat((h0[None], h[:-1])))).tanh()
            err = scan(w.abs(), (f-h).abs(), zero)
            if torch.isfinite(err).all() and err.max() <= 1e-12:
                break
            h = (h + scan((1-f.square()).unsqueeze(-1)*w, f-h, zero)).clamp(-1, 1)
        else:
            h = reference(x, w, h0)
            err = torch.zeros_like(h)
            ctx.replay = True
        ctx.save_for_backward(h, w, h0)
        flag = x.new_tensor(int(not getattr(ctx, 'replay', False)))
        ctx.mark_non_differentiable(flag)
        return h, flag

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g, unused):
        h, w, h0 = ctx.saved_tensors
        wt = w.transpose(-1, -2)
        s = 1-h.square()
        a = torch.zeros_like(w)
        a[:-1] = wt[1:] * s[1:].unsqueeze(-2)
        lam = scan(a.flip(0), g.flip(0), torch.zeros_like(h0)).flip(0)
        dx = s * lam
        prev = torch.cat((h0[None], h[:-1]))
        return dx, dx.unsqueeze(-1)*prev.unsqueeze(-2), mv(wt[0], dx[0]), None


def test(device="cpu"):
    torch.set_num_threads(1)
    empty_b = torch.empty(0, 2, 3, 4, dtype=torch.float64, device=device)
    empty_a = torch.empty(0, 2, 3, 4, 4, dtype=torch.float64, device=device)
    empty_init = torch.zeros(2, 3, 4, dtype=torch.float64, device=device)
    empty_result = scan(empty_a, empty_b, empty_init)
    assert empty_result.shape == empty_b.shape
    hits = total = 0
    worst = 0.
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        for n in (1, 17, 128, 513):
            for budget in (0, 9):
                def rand(*shape):
                    return torch.randn(*shape, dtype=torch.float64, device=device)
                args = (rand(n, 2, 3, 4), rand(n, 2, 3, 4, 4)*.2, rand(2, 3, 4))
                x, w, h = [v.requires_grad_() for v in args]
                ref = reference(*args)
                y, ok = Tree.apply(*args, budget)
                hits += int(ok)
                total += 1
                if budget == 0:
                    assert not ok
                parts = []
                for i in range(0, n, 31):
                    part, _ = Tree.apply(x[i:i+31], w[i:i+31], h, budget)
                    parts.append(part)
                    h = part[-1]
                def grads(v, args=args):
                    return torch.autograd.grad((v.sin()+v.square()).sum(), args)
                expected = grads(ref)
                for result in (y, torch.cat(parts)):
                    for u, v in zip((result, *grads(result)), (ref, *expected)):
                        torch.testing.assert_close(u, v, atol=1e-9, rtol=0)
                        worst = max(worst, float((u-v).detach().abs().max()))
    assert hits > 0
    print({"cases": total, "direct": hits, "max_error": worst})


if __name__ == '__main__':
    import os
    if os.environ.get("ANC_CUDA_CONTRACT") == "1":
        assert torch.cuda.is_available(), "CUDA contract requested without CUDA"
        test(device="cuda")
    else:
        test()
