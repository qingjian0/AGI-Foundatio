"""Research ablation inspired by Gated DeltaNet and Titans, not faithful reproductions."""
import json

import torch
from native_learned_recency import examples
from torch import nn
from torch.nn import functional as F


class Memory(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.k=nn.Embedding(256,64)
        self.v=nn.Embedding(256,64)
        self.gates=nn.Linear(128,129)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        with torch.no_grad():
            self.gates.bias[1:65].fill_(5)
            self.gates.bias[65:].fill_(-5)

    def forward(self,x):
        k=F.normalize(self.k(x[:,:-1:2]),dim=-1)
        v=self.v(x[:,1:-1:2])
        g=self.gates(torch.cat((k,v),-1)).sigmoid()
        s=k.new_zeros(x.size(0),64,64)
        m=torch.zeros_like(s)
        for i in range(k.size(1)):
            key=k[:,i]
            if self.mode!="delta":
                s=s*g[:,i,1:65,None]
            e=v[:,i]-torch.bmm(s,key[:,:,None]).squeeze(-1)
            u=(g[:,i,:1]*e)[:,:,None]*key[:,None,:]
            if self.mode=="momentum":
                m=m*g[:,i,65:,None]+u
                u=m
            s=s+u
        q=F.normalize(self.k(x[:,-1]),dim=-1)
        return torch.bmm(s,q[:,:,None]).squeeze(-1)@self.v.weight.T

def run(seed,mode):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1000)
    model=Memory(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for step in range(2000):
        x,y=examples(rng,(4,8)[step%2],16,False)
        opt.zero_grad()
        F.cross_entropy(model(x),y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    results={}
    with torch.no_grad():
        for n in (4,8,16):
            x,y=examples(torch.Generator().manual_seed(90001+n),n,256,True)
            hit=model(x).argmax(-1).eq(y).reshape(3,256)
            results[n]={"paired": int((hit[0]&hit[1]).sum()),"latest": int(hit[:2].sum()),"control": int(hit[2].sum())}
    return {"seed": seed,"mode": mode,"results": results}

if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps([run(s,m) for m in ("delta","gated","momentum") for s in (17,29,43)],indent=2))
