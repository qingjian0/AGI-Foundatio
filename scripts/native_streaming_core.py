"""Stable hybrid streaming reference with explicit recurrent and local state."""
import torch
from native_hybrid_core import HybridCore
from native_stable_delta import step
from torch.nn import functional as F


class StreamingCore(HybridCore):
    def forward(self,tokens,state=None,return_state=False):
        x=self.emb(tokens)
        z=self.norm(x)
        q,k,v=self.qkv(z).chunk(3,-1)
        q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        d,b,w=self.gates(z).sigmoid().chunk(3,-1)
        a,c=self.mix(z).sigmoid().chunk(2,-1)
        if state is None:
            s=x.new_zeros(x.size(0),x.size(-1),x.size(-1),dtype=torch.float32)
            keys,values=k[:,:0],v[:,:0]
        else:
            s,keys,values=state
        outputs=[]
        for t in range(x.size(1)):
            s=step(s,k[:,t],v[:,t],d[:,t],b[:,t],w[:,t])
            memory=(q[:,t,None,:].float()@s).squeeze(1).to(x.dtype)
            keys=torch.cat((keys,k[:,t:t+1]),1)[:,-self.window:]
            values=torch.cat((values,v[:,t:t+1]),1)[:,-self.window:]
            scores=(keys*q[:,t,None,:]).sum(-1)*8
            local=(scores.softmax(-1)[...,None]*values).sum(1)
            outputs.append(a[:,t]*memory+c[:,t]*local)
        h=x+self.out(torch.stack(outputs,1))
        h=h+self.ff(h)
        logits=self.final(h)@self.emb.weight.T
        return (logits,(s,keys,values)) if return_state else logits

def smoke():
    torch.manual_seed(17)
    model=StreamingCore()
    x=torch.randint(256,(2,65))
    y=model(x)
    for size in (1,7,16,32):
        state=None
        parts=[]
        for chunk in x.split(size,1):
            out,state=model(chunk,state,True)
            parts.append(out)
        torch.testing.assert_close(y,torch.cat(parts,1),atol=2e-5,rtol=2e-5)
        assert state[1].size(1)<=model.window
    F.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("PASS streaming equivalence and gradients")
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
