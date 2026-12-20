"""Matched CPU FP64 next-byte training regression on synthetic English."""
import copy
import math
import torch
from torch import nn
from anc_tree_vjp import Tree, reference


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 32)
        self.w = nn.Parameter(torch.randn(8, 4, 4) * .08)
        self.head = nn.Linear(32, 256)

    def forward(self, tokens, tree, state=None):
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [time, batch]")
        if tokens.dtype != torch.long:
            raise TypeError("tokens must use torch.long byte IDs")
        t, b = tokens.shape
        x = self.embed(tokens).reshape(t, b, 8, 4)
        w = self.w.expand(t, b, -1, -1, -1)
        if state is None:
            state = x.new_zeros(b, 8, 4)
        elif state.shape != (b, 8, 4) or state.device != x.device or state.dtype != x.dtype:
            raise ValueError(
                f"state must have shape {(b, 8, 4)} and match token device and model dtype")
        if t == 0:
            empty_logits = self.head(x.new_empty(0, b, 32))
            return empty_logits, 0, state
        y, ok = Tree.apply(x, w, state, 9) if tree else (reference(x, w, state), 0)
        return self.head(y.flatten(2)), int(ok), y[-1]


def batch(start, device="cpu"):
    # Disjoint numeric IDs, shared template. No formal corpus.
    return torch.tensor([list(f"the red bird visits nest {i:04d} at noon.\n".encode())
                         for i in range(start, start+8)], device=device).T.contiguous()


def loss(model, data, tree):
    logits, ok, _ = model(data[:-1], tree)
    return nn.functional.cross_entropy(logits.flatten(0, 1), data[1:].flatten()), ok


def run(seed, device="cpu"):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    a = LM().to(device).double()
    b = copy.deepcopy(a)
    opts = [torch.optim.AdamW(m.parameters(), lr=.01) for m in (a,b)]
    val = batch(9000, device=device)
    empty_state = torch.randn(8, 8, 4, dtype=torch.float64, device=device)
    empty_logits, empty_ok, carried_state = b(
        torch.empty(0, 8, dtype=torch.long, device=device), True, empty_state)
    assert empty_logits.shape == (0, 8, 256)
    assert empty_ok == 0 and carried_state is empty_state
    try:
        b(torch.empty(0, 8, dtype=torch.long, device=device), True,
          torch.zeros(7, 8, 4, dtype=torch.float64, device=device))
    except ValueError:
        pass
    else:
        raise AssertionError("state batch mismatch was accepted")
    before = loss(a, val, False)[0].item()/math.log(2)
    direct = 0
    peak = dict(loss=0., grad=0., weight=0.)

    def check(key, u, v):
        torch.testing.assert_close(u, v, atol=1e-8, rtol=0)
        peak[key] = max(peak[key], (u-v).detach().abs().max().item())

    for step in range(32):
        data = batch(8*step, device=device)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        left, _ = loss(a, data, False)
        right, ok = loss(b, data, True)
        direct += ok
        check('loss', left, right)
        left.backward()
        right.backward()
        for p,q in zip(a.parameters(), b.parameters()):
            check('grad', p.grad, q.grad)
        for opt in opts:
            opt.step()
        for p,q in zip(a.parameters(), b.parameters()):
            check('weight', p, q)
    with torch.no_grad():
        ref, _ = loss(a, val, False)
        result, accepted = loss(b, val, True)
        check('loss', ref, result)
        after = result.item()/math.log(2)
        altered = val.clone()
        altered[16:] = (altered[16:]+1)%256
        check_prefix = b(val, True)[0][:16]
        torch.testing.assert_close(check_prefix, b(altered, True)[0][:16], atol=1e-9, rtol=0)
        tokens = val[:-1]
        full_logits, _, _ = b(tokens, True)
        chunk_logits = []
        state = None
        for chunk in tokens.split(7):
            logits, _, state = b(chunk, True, state)
            chunk_logits.append(logits)
        torch.testing.assert_close(torch.cat(chunk_logits), full_logits,
                                   atol=1e-9, rtol=0)
    full_logits, _, _ = b(tokens, True)
    probe = torch.randn_like(full_logits)
    full_grads = torch.autograd.grad((full_logits * probe).sum(), tuple(b.parameters()))
    stream_grad_error = 0.
    for width in (1, 7, 13, 64):
        chunk_logits = []
        state = None
        for chunk in tokens.split(width):
            logits, _, state = b(chunk, True, state)
            chunk_logits.append(logits)
        chunked_logits = torch.cat(chunk_logits)
        torch.testing.assert_close(chunked_logits, full_logits, atol=1e-9, rtol=0)
        chunked_grads = torch.autograd.grad(
            (chunked_logits * probe).sum(), tuple(b.parameters()))
        for full, chunked in zip(full_grads, chunked_grads):
            torch.testing.assert_close(full, chunked, atol=1e-8, rtol=0)
            stream_grad_error = max(
                stream_grad_error, (full - chunked).abs().max().item())
    assert direct == 32 and accepted and after < before
    print(dict(seed=seed, params=sum(p.numel() for p in a.parameters()),
               direct=direct, initial_bpb=before, final_bpb=after,
               stream_grad_error=stream_grad_error, peak=peak))


if __name__ == '__main__':
    import os
    torch.set_num_threads(1)
    if os.environ.get("ANC_CUDA_CONTRACT") == "1":
        assert torch.cuda.is_available(), "CUDA contract requested without CUDA"
        for seed in (17, 29, 43):
            run(seed, device="cuda")
    else:
        for seed in (17, 29, 43):
            run(seed)
