"""Learn recency from supervised duplicate writes, without stale-slot masking."""
import json

import torch
from native_query_switch import OFFSETS, batch
from torch import nn
from torch.nn import functional as F


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.address = nn.Parameter(torch.zeros(32, 32))
        self.recency = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        k = self.embedding(x[:, :-1:2])
        v = self.embedding(x[:, 1:-1:2])
        q = self.embedding(x[:, -1]) @ self.address
        age = torch.arange(k.size(1), device=x.device) - k.size(1) + 1
        scores = (k * q[:, None]).sum(-1) / 32**0.5
        scores = scores + self.recency * age
        return (scores.softmax(-1).unsqueeze(-1) * v).sum(1) @ self.embedding.weight.T

def examples(rng, n, size, held):
    x, _ = batch(rng, size, n, held)
    p = x[::2, :-1]
    keys, vals = p[:, ::2], p[:, 1::2]
    offsets = OFFSETS[16:] if held else OFFSETS[:16]
    alt = (keys[:, :1] + offsets) % 32 + 128
    valid = alt != vals[:, :1]
    idx = torch.rand(alt.shape, generator=rng).masked_fill(~valid, -1).argmax(1)
    new = alt.gather(1, idx[:, None])
    cut = 2 * (n // 2)
    a = torch.cat((p[:, :cut], keys[:, :1], new, p[:, cut:]), 1)
    b = a.clone()
    b[:, 1], b[:, cut+1] = a[:, cut+1], a[:, 1]
    c = torch.cat((a, keys[:, :1]), 1)
    d = torch.cat((b, keys[:, :1]), 1)
    e = torch.cat((a, keys[:, 1:2]), 1)
    return torch.cat((c,d,e)), torch.cat((new[:,0],vals[:,0],vals[:,1]))

def run(seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1000)
    m = Memory()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for _ in range(2000):
        x,y = examples(rng,4,16,False)
        opt.zero_grad()
        F.cross_entropy(m(x),y).backward()
        opt.step()
    result = {}
    with torch.no_grad():
        for n in (4,8,16):
            x,y = examples(torch.Generator().manual_seed(90001+n),n,256,True)
            hit = m(x).argmax(-1).eq(y).reshape(3,256)
            result[n] = {"paired": int((hit[0]&hit[1]).sum()),"latest": int(hit[:2].sum()),"control": int(hit[2].sum())}
    return {"seed": seed,"recency": float(m.recency.detach()),"results": result}

if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([run(s) for s in (17,29,43)],indent=2))
