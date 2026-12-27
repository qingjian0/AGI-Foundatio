"""Compare full projective state paths and first derivatives in float64."""

import torch


def scan(m, h):
    p = m
    stride = 1
    while stride < len(p):
        p = torch.cat((p[:stride], p[stride:] @ p[:-stride]), 0)
        p = p / p.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(p.dtype).tiny)
        stride *= 2
    v = p @ torch.stack((h, torch.ones_like(h)), -1).unsqueeze(-1)
    return v[..., 0, 0] / v[..., 1, 0]


def serial(m, h):
    out = []
    for a in m:
        h = (a[..., 0, 0] * h + a[..., 0, 1]) / (a[..., 1, 0] * h + a[..., 1, 1])
        out.append(h)
    return torch.stack(out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    worst = [0.0, 0.0, 0.0]
    n = 0
    for seed in range(4):
        torch.manual_seed(seed)
        for t in (1, 17, 128, 1024):
            m = (torch.rand(t, 8, 2, 2, dtype=torch.float64) + 0.1).requires_grad_()
            h = torch.rand(8, dtype=torch.float64, requires_grad=True)
            a, b = scan(m, h), serial(m, h)
            g = torch.randn_like(a)
            ga = torch.autograd.grad(a, (m, h), g)
            gb = torch.autograd.grad(b, (m, h), g)
            errors = [(a - b).abs().max().item()]
            errors.extend((x - y).abs().max().item() for x, y in zip(ga, gb, strict=True))
            assert all(error < 1e-10 for error in errors), errors
            worst = [max(x, y) for x, y in zip(worst, errors, strict=True)]
            n += 1
    print({"cases": n, "state_error": worst[0], "matrix_grad_error": worst[1],
           "initial_grad_error": worst[2]})
