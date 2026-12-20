import hashlib
import json
import math
import time
from pathlib import Path

import torch
from native_fcp_lm import LM
from native_mqar_compete import Attention
from torch import nn
from torch.nn import functional as F


class Hybrid(LM):
    def __init__(self,d=32):
        super().__init__(d=d)
        self.local=nn.ModuleList(nn.Linear(d,3*d) for _ in self.blocks)
        self.mix=nn.Parameter(torch.zeros(len(self.blocks)))
        for i,layer in enumerate(self.blocks):
            layer["out"].register_forward_hook(self.hook(i))
    def hook(self,i):
        def apply(module,args,y):
            q,k,v=self.local[i](args[0]).chunk(3,-1)
            t=q.shape[1]
            p=torch.arange(t,device=q.device)
            mask=(p[:,None]>=p[None,:]) & (p[:,None]-p[None,:]<16)
            a=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask).squeeze(1)
            return y+self.mix[i].sigmoid()*a
        return apply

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
    count=lambda m:sum(p.numel() for p in m.parameters())
    target=count(Hybrid())
    aw=min(range(16,81,4),key=lambda d:abs(count(Attention(d))-target))
    dw=min(range(16,81,4),key=lambda d:abs(count(LM(d=d))-target))
    for seed in (17,29,43):
        for mode in ("delta","hybrid","attention"):
            torch.manual_seed(seed)
            m=LM(d=dw) if mode=="delta" else Hybrid() if mode=="hybrid" else Attention(aw)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed)
            start=time.perf_counter()
            for step in range(1,601):
                x,y=batch(tr,g,128)
                z=m(x)
                loss=F.cross_entropy(z.reshape(-1,256),y.flatten())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if step in (200,600):
                    elapsed=time.perf_counter()-start
                    m.eval()
                    with torch.no_grad():
                        for t in (32,128,256):
                            eg=torch.Generator().manual_seed(2026)
                            losses=[]
                            for _ in range(16):
                                x,y=batch(te,eg,t)
                                losses.append(float(F.cross_entropy(m(x).reshape(-1,256),y.flatten())))
                            print(json.dumps({"seed": seed,"mode": mode,"step": step,"length": t,"params": count(m),"bpb": sum(losses)/len(losses)/math.log(2),"seconds": elapsed}),flush=True)
                    m.train()
if __name__=="__main__":main()
