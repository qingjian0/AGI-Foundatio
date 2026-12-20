"""Synthetic recurrent memory pilot; fixed key/value boundaries."""
import json

import torch
from native_learned_recency import examples
from torch import nn
from torch.nn import functional as F


class DeltaMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Embedding(256, 64)
        self.values = nn.Embedding(256, 64)
        self.gate = nn.Linear(128, 1)

    def forward(self, x):
        k = F.normalize(self.keys(x[:, :-1:2]), dim=-1)
        v = self.values(x[:, 1:-1:2])
        beta = self.gate(torch.cat((k,v), -1)).sigmoid()
        state = k.new_zeros(x.size(0),64,64)
        for i in range(k.size(1)):
            key = k[:,i]
            error = v[:,i] - torch.bmm(state,key.unsqueeze(-1)).squeeze(-1)
            state = state + (beta[:,i]*error).unsqueeze(-1)*key.unsqueeze(1)
        q = F.normalize(self.keys(x[:,-1]),dim=-1)
        return torch.bmm(state,q.unsqueeze(-1)).squeeze(-1) @ self.values.weight.T

def run(seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1000)
    model = DeltaMemory()
    opt = torch.optim.AdamW(model.parameters(),lr=0.003)
    for step in range(2000):
        x,y = examples(rng,4,16,False)
        opt.zero_grad()
        loss = F.cross_entropy(model(x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
    results = {}
    with torch.no_grad():
        for n in (4,8,16):
            x,y = examples(torch.Generator().manual_seed(90001+n),n,256,True)
            hit = model(x).argmax(-1).eq(y).reshape(3,256)
            results[n] = {"paired": int((hit[0]&hit[1]).sum()),"latest": int(hit[:2].sum()),"control": int(hit[2].sum())}
    return {"seed": seed,"parameters": sum(p.numel() for p in model.parameters()),"results": results}

if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([run(s) for s in (17,29,43)],indent=2))
