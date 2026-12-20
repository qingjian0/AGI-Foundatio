import torch
from native_rope import rope
from native_scale_compete import ScaledLM
from torch import nn


class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.blocks=nn.ModuleList([nn.ModuleDict({"norm": nn.LayerNorm(d),"qkv": nn.Linear(d,3*d),"out": nn.Linear(d,d),"ff": nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))}) for _ in range(2)])
        self.norm=nn.LayerNorm(d)
    def forward(self,t):
        x=self.emb(t)
        for b in self.blocks:
            q,k,v=b["qkv"](b["norm"](x)).chunk(3,-1)
            a=nn.functional.scaled_dot_product_attention(rope(q)[:,None],rope(k)[:,None],v[:,None],is_causal=True)[:,0]
            x=x+b["out"](a)
            x=x+b["ff"](x)
        return self.norm(x)@self.emb.weight.T

def batch(g,b,n):
    keys=torch.rand(b,96,generator=g).argsort(-1)[:,:n]+1
    vals=torch.randint(128,256,(b,n),generator=g)
    order=torch.rand(b,n,generator=g).argsort(-1)
    facts=torch.stack((keys,vals),-1).flatten(1)
    query=torch.stack((keys.gather(1,order),vals.gather(1,order)),-1).flatten(1)
    x=torch.cat((facts,torch.zeros(b,1,dtype=torch.long),query),1)
    return x,torch.arange(2*n+1,4*n,2)

def logits(m,x):
    y=m(x[:,:-1])
    return y[0] if isinstance(y,tuple) else y

def main():
    torch.set_num_threads(1)
    target=sum(p.numel() for p in ScaledLM(32,2,True).parameters())
    width=min(range(16,65,2),key=lambda d:abs(sum(p.numel() for p in Attention(d).parameters())-target))
    for seed in (17,29,43):
        for mode in ("fixed","adaptive","attention"):
            torch.manual_seed(seed)
            m=Attention(width) if mode=="attention" else ScaledLM(32,2,mode=="adaptive")
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(600):
                x,idx=batch(g,8,4 if step<200 else 8)
                y=logits(m,x)[:,idx]
                loss=nn.functional.cross_entropy(y.flatten(0,1),x[:,idx+1].flatten())
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,idx=batch(torch.Generator().manual_seed(999),64,n)
                    y=logits(m,x)[:,idx]
                    ok=y.argmax(-1)==x[:,idx+1]
                    print({"seed": seed,"mode": mode,"n": n,"params": sum(p.numel() for p in m.parameters()),"accuracy": float(ok.float().mean()),"all_queries": float(ok.all(-1).float().mean())},flush=True)
if __name__=="__main__":main()
