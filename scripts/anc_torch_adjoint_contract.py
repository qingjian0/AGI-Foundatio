"""Exact serial reference with explicit first-order recurrence VJP.
Not a parallel Newton solver. Compare against autograd before integration.
"""
import torch


class Recurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, h0):
        h = h0
        states = []
        for xt, wt in zip(x, w):
            h = torch.tanh(xt + (wt @ h.unsqueeze(-1)).squeeze(-1))
            states.append(h)
        y = torch.stack(states)
        ctx.save_for_backward(y, w, h0)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        y, w, h0 = ctx.saved_tensors
        dx = torch.empty_like(y)
        dw = torch.empty_like(w)
        a = torch.zeros_like(h0)
        for t in range(len(y)-1, -1, -1):
            z = (1-y[t].square())*(g[t]+a)
            dx[t] = z
            prev = h0 if t == 0 else y[t-1]
            dw[t] = z.unsqueeze(-1)*prev.unsqueeze(-2)
            a = (w[t].transpose(-1,-2) @ z.unsqueeze(-1)).squeeze(-1)
        return dx, dw, a

def reference(x,w,h):
    ys = []
    for xt,wt in zip(x,w):
        h = torch.tanh(xt+(wt@h.unsqueeze(-1)).squeeze(-1))
        ys.append(h)
    return torch.stack(ys)

def test():
    import os

    device = "cuda" if os.environ.get("ANC_CUDA_CONTRACT") == "1" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ANC_CUDA_CONTRACT=1 requires CUDA")
    print("adjoint device", device, torch.cuda.get_device_name() if device == "cuda" else "CPU")
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for n in (1,17,128):
            x = torch.randn(n,2,3,4,device=device,dtype=torch.float64).requires_grad_()
            w = (torch.randn(n,2,3,4,4,device=device,dtype=x.dtype)*.3).requires_grad_()
            h = torch.randn(2,3,4,device=device,dtype=x.dtype).requires_grad_()
            args = (x,w,h)
            ref = reference(*args)
            out = Recurrence.apply(*args)
            g = torch.randn_like(out)
            expected = torch.autograd.grad(ref,args,g)
            actual = torch.autograd.grad(out,args,g)
            torch.testing.assert_close(out,ref)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
            carry=h
            parts=[]
            for i in range(0,n,7):
                part=Recurrence.apply(x[i:i+7],w[i:i+7],carry)
                parts.append(part)
                carry=part[-1]
            joined=torch.cat(parts)
            torch.testing.assert_close(joined,ref)
            for a,b in zip(torch.autograd.grad(joined,args,g),expected):
                torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    print("PASS 9 forward/VJP/chunk cases")

if __name__ == "__main__":
    test()
