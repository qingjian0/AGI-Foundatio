"""Synthetic multi-hop retrieval with disjoint training/test edges."""
import json

import torch
from torch import nn
from torch.nn import functional as F


def batch(rng,size,hops,held):
    # Train/test edges use disjoint modular offsets; random starting nodes.
    offsets = torch.arange(1,32,2) if held else torch.arange(2,32,2)
    nodes = torch.randint(32,(size,1),generator=rng)
    for _ in range(hops):
        candidates = (nodes[:,-1:] + offsets) % 32
        valid = ~(candidates[:,:,None] == nodes[:,None,:]).any(-1)
        assert valid.any(1).all()
        idx = torch.rand(valid.shape,generator=rng).masked_fill(~valid,-1).argmax(1)
        nodes = torch.cat((nodes,candidates.gather(1,idx[:,None])),1)
    k,v = nodes[:,:-1],nodes[:,1:]
    order = torch.rand(size,hops,generator=rng).argsort(1)
    return k.gather(1,order),v.gather(1,order),nodes[:,0],nodes[:,1:]

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32,64)
        self.address = nn.Parameter(torch.eye(64))
        self.temperature = nn.Parameter(torch.tensor(2.0))

    def forward(self,k,v,q,hops):
        keys = F.normalize(self.emb(k),dim=-1)
        values = self.emb(v)
        state = self.emb(q)
        outputs = []
        for _ in range(hops):
            query = F.normalize(state @ self.address,dim=-1)
            scores = (keys * query[:,None]).sum(-1)*self.temperature.exp().clamp(max=100)
            state = (scores.softmax(-1).unsqueeze(-1)*values).sum(1)
            outputs.append(state @ self.emb.weight.T)
        return torch.stack(outputs,1)

def run(seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1000)
    model = Model()
    opt = torch.optim.AdamW(model.parameters(),lr=0.003)
    for step in range(1200):
        hops = 1+step%4
        k,v,q,y = batch(rng,32,hops,False)
        opt.zero_grad()
        F.cross_entropy(model(k,v,q,hops).flatten(0,1),y.flatten()).backward()
        opt.step()
    results = {}
    with torch.no_grad():
        for hops in (1,2,4,8):
            k,v,q,y = batch(torch.Generator().manual_seed(90000+hops),256,hops,True)
            hit = model(k,v,q,hops).argmax(-1).eq(y)
            results[hops] = {"final": int(hit[:,-1].sum()),"all_steps": int(hit.all(1).sum()),"total": 256}
    return {"seed": seed,"results": results}

if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([run(s) for s in (17,29,43)],indent=2))
