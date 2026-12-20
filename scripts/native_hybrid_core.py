"""Reference token-level hybrid core; independent erase/write, bounded local attention."""
import torch
from torch import nn
from torch.nn import functional as F


class HybridCore(nn.Module):
    def __init__(self,d=64,window=16,vocab=256):
        super().__init__()
        self.window=window
        self.emb=nn.Embedding(vocab,d)
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.gates=nn.Linear(d,3*d)
        self.mix=nn.Linear(d,2*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.SiLU(),nn.Linear(4*d,d))
        self.final=nn.LayerNorm(d)

    def forward(self,tokens):
        x=self.emb(tokens)
        z=self.norm(x)
        q,k,v=self.qkv(z).chunk(3,-1)
        q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        decay,erase,write=self.gates(z).sigmoid().chunk(3,-1)
        a,b=self.mix(z).sigmoid().chunk(2,-1)
        s=x.new_zeros(x.size(0),x.size(-1),x.size(-1))
        outputs=[]
        for t in range(x.size(1)):
            key=k[:,t]
            s=s*decay[:,t,None,:]
            pred=torch.bmm(s,key[:,:,None]).squeeze(-1)
            update=write[:,t]*v[:,t]-erase[:,t]*pred
            s=s+update[:,:,None]*key[:,None,:]
            memory=torch.bmm(s,q[:,t,:,None]).squeeze(-1)
            start=max(0,t-self.window+1)
            scores=(k[:,start:t+1]*q[:,t,None,:]).sum(-1)*8
            local=(scores.softmax(-1)[:,:,None]*v[:,start:t+1]).sum(1)
            outputs.append(a[:,t]*memory+b[:,t]*local)
        h=x+self.out(torch.stack(outputs,1))
        h=h+self.ff(h)
        return self.final(h)@self.emb.weight.T

def smoke():
    torch.manual_seed(17)
    model=HybridCore()
    x=torch.randint(256,(2,32))
    y=model(x)
    assert y.shape==(2,32,256)
    with torch.no_grad():
        torch.testing.assert_close(y[:,:16],model(x[:,:16]),atol=1e-5,rtol=1e-5)
    loss=F.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten())
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("PASS",sum(p.numel() for p in model.parameters()),float(loss.detach()))

if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
