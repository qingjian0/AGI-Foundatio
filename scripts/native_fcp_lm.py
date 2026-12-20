import copy
import json
import time

import torch
from native_chunk_full_output import parallel, recurrent
from torch import nn
from torch.nn import functional as F


class LM(nn.Module):
    def __init__(self,d=32,heads=4,layers=2,chunk=32):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.blocks=nn.ModuleList(nn.ModuleDict({"norm": nn.LayerNorm(d),"proj": nn.Linear(d,3*d+heads),"out": nn.Linear(d,d),"ff": nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))}) for _ in range(layers))
        self.norm=nn.LayerNorm(d)
        self.heads=heads
        self.chunk=chunk
    def forward(self,x):
        x=self.emb(x)
        n,t,d=x.shape
        h=self.heads
        p=d//h
        for layer in self.blocks:
            q,k,v,b=layer["proj"](layer["norm"](x)).split((d,d,d,h),-1)
            def pack(z):
                return z.reshape(n,t,h,p).transpose(1,2).reshape(n*h,t,p)
            q,k,v=map(pack,(q,k,v))
            q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
            b=b.sigmoid().transpose(1,2).reshape(n*h,t)
            s=x.new_zeros(n*h,p,p)
            y,_=parallel(q,k,v,b,s,self.chunk) if self.chunk else recurrent(q,k,v,b,s)
            y=y.reshape(n,h,t,p).transpose(1,2).reshape(n,t,d)
            x=x+layer["out"](y)
            x=x+layer["ff"](x)
        return self.norm(x)@self.emb.weight.T

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,128,257):
            a=LM(chunk=0).double()
            b=copy.deepcopy(a)
            b.chunk=32
            opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (a,b)]
            elapsed=[0.,0.]
            for step in range(5):
                x=torch.randint(256,(2,t+1))
                outputs=[]
                for i,(m,opt) in enumerate(zip((a,b),opts)):
                    start=time.perf_counter()
                    y=m(x[:,:-1])
                    loss=F.cross_entropy(y.reshape(-1,256),x[:,1:].flatten())
                    opt.zero_grad();loss.backward();opt.step()
                    elapsed[i]+=time.perf_counter()-start
                    outputs.append(y.detach())
                torch.testing.assert_close(*outputs,atol=1e-8,rtol=1e-8)
                for p,q in zip(a.parameters(),b.parameters()):
                    torch.testing.assert_close(p,q,atol=1e-8,rtol=1e-8)
            with torch.no_grad():
                torch.testing.assert_close(b(x[:,:t//2]),b(x[:,:t])[:,:t//2],atol=1e-8,rtol=1e-8)
            print(json.dumps({"seed": seed,"length": t,"params": sum(p.numel() for p in b.parameters()),"recurrent_seconds": elapsed[0],"parallel_seconds": elapsed[1],"speedup": elapsed[0]/elapsed[1]}),flush=True)
if __name__=="__main__":main()
