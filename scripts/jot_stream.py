"""Streaming sign fingerprint directory. Count collisions as explicit lookup failures."""
import json

import torch
from torch.nn.functional import normalize, one_hot


def run(n, seed):
    b, d, banks = 32, 32, n//32
    gen = torch.Generator().manual_seed(seed+100*n)
    keys = normalize(torch.randn(b,n,d,generator=gen),dim=-1)
    initial = torch.randint(32,(b,n),generator=gen)
    rows = torch.arange(b)
    updates = [(torch.rand(b,n//2,generator=gen).argsort(1),
                torch.randint(1,32,(b,n//2),generator=gen)) for _ in range(16)]
    powers = 2**torch.arange(32)
    def fp(x):
        return ((x>0).long() @ powers).int()

    for mode in ("sign","least","residual"):
        state = torch.zeros(b,banks,d,32)
        inv = torch.eye(d).repeat(b,banks,1,1)/1e-5
        load = torch.zeros(b,banks,dtype=torch.int32)
        codes = torch.empty(b,n,dtype=torch.int32)
        dest = torch.empty(b,n,dtype=torch.uint8)
        target = initial.clone()

        def write(x, bank, y):
            k = x.unsqueeze(-1)
            u = inv[rows,bank] @ k  # noqa: B023
            z = k.mT @ u
            assert (z>0).all()
            inv[rows,bank] -= (u @ u.mT)/(1+z)  # noqa: B023
            s = state[rows,bank]  # noqa: B023
            state[rows,bank] = s + (u/z) @ (one_hot(y,32)[:,None] - k.mT @ s)  # noqa: B023

        def lookup(x):
            if mode == "sign":  # noqa: B023
                return fp(x).long() % banks
            matches = codes == fp(x)[:,None]  # noqa: B023
            assert (matches.sum(1)==1).all(), "ambiguous fingerprint"
            return dest[rows,matches.int().argmax(1)].long()  # noqa: B023

        for j in range(n):
            x = keys[:,j]
            if mode == "sign":
                bank = lookup(x)
            elif mode == "least":
                bank = load.argmin(1)
            else:
                k = x[:,None,:,None]
                score = (k.mT @ inv @ k).reshape(b,banks)
                bank = score.masked_fill(load>=32,-torch.inf).argmax(1)
            codes[:,j], dest[:,j] = fp(x), bank.byte()
            load[rows,bank] += 1
            write(x,bank,target[:,j])
        if mode != "sign":
            assert (load==32).all()
        for order, delta in updates:
            for idx, offset in zip(order.T,delta.T):
                x = keys[rows,idx]
                target[rows,idx] = (target[rows,idx]+offset)%32
                write(x,lookup(x),target[rows,idx])
        pred = torch.stack([(x[:,None] @ state[rows,lookup(x)]).squeeze(1).argmax(1)
                            for x in keys.transpose(0,1)],1)
        assert torch.isfinite(state).all()
        ok = pred==target
        print(json.dumps({"seed": seed,"n": n,"mode": mode,"hot": int(ok[:,:n//2].sum()),
              "cold": int(ok[:,n//2:].sum()),"perfect": int(ok.all(1).sum()),
              "max_load": int(load.max()),"index_bytes": 0 if mode=="sign" else 5*n+4*banks}),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for n in (64,128,256):
        for seed in (17,29,43):
            run(n,seed)
