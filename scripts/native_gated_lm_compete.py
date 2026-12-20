import hashlib
import json
import math
import time
from pathlib import Path

import torch
from native_gated_fcp import chunk
from torch import nn
from torch.nn import functional as F


class LM(nn.Module):
    def __init__(self,gated,d=32,h=4):
        super().__init__()
        self.gated=gated
        self.h=h
        self.emb=nn.Embedding(256,d)
        self.blocks=nn.ModuleList(nn.ModuleDict({"norm": nn.LayerNorm(d),"proj": nn.Linear(d,3*d+2*h),"out": nn.Linear(d,d),"ff": nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))}) for _ in range(2))
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        x=self.emb(x)
        n,t,d=x.shape
        h=self.h
        p=d//h
        for l in self.blocks:
            q,k,v,b,a=l["proj"](l["norm"](x)).split((d,d,d,h,h),-1)
            def pack(z):return z.reshape(n,t,h,p).transpose(1,2).reshape(n*h,t,p)
            q,k,v=map(pack,(q,k,v))
            q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
            b=b.sigmoid().transpose(1,2).reshape(n*h,t)
            a=(-F.softplus(a-4)).exp().transpose(1,2).reshape(n*h,t) if self.gated else torch.ones_like(b)
            y,_=chunk(q,k,v,b,a,x.new_zeros(n*h,p,p),32)
            x=x+l["out"](y.reshape(n,h,t,p).transpose(1,2).reshape(n,t,d))
            x=x+l["ff"](x)
        return self.norm(x)@self.emb.weight.T

def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    paths=sorted((p for p in root.rglob("*.md") if ".git" not in p.parts and p.stat().st_size>=512),key=lambda p:hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest())
    cut=max(1,len(paths)//5)
    groups=[b"\n".join(p.read_bytes() for p in ps) for ps in (paths[cut:],paths[:cut])]
    print(json.dumps({"corpus_sha": [hashlib.sha256(x).hexdigest() for x in groups],"corpus_bytes": list(map(len,groups))}),flush=True)
    tr,te=[torch.tensor(list(x)) for x in groups]
    def batch(data,g,t):
        i=torch.randint(len(data)-t,(256//t,),generator=g)[:,None]+torch.arange(t+1)
        z=data[i];return z[:,:-1],z[:,1:]
    for seed in (17,29,43):
        for gated in (False,True):
            torch.manual_seed(seed)
            m=LM(gated)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed)
            start=time.perf_counter()
            for step in range(1,601):
                x,y=batch(tr,g,128)
                loss=F.cross_entropy(m(x).reshape(-1,256),y.flatten())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if step in (200,600):
                    elapsed=time.perf_counter()-start
                    with torch.no_grad():
                        for t in (32,128,256):
                            eg=torch.Generator().manual_seed(2026)
                            losses=[]
                            for _ in range(16):
                                x,y=batch(te,eg,t)
                                losses.append(float(F.cross_entropy(m(x).reshape(-1,256),y.flatten())))
                            print(json.dumps({"seed": seed,"gated": gated,"step": step,"length": t,"params": sum(p.numel() for p in m.parameters()),"bpb": sum(losses)/len(losses)/math.log(2),"seconds": elapsed}),flush=True)
if __name__=="__main__":main()
