"""Independent lightweight MTP pilot with tied vocabulary projection."""
import torch
from native_rope_lm import RotaryLM
from torch import nn
from torch.nn import functional as F


class MultiTokenLM(RotaryLM):
    def __init__(self,*args,horizons=4,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.emb.embedding_dim
        self.heads=nn.ModuleList(nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.LayerNorm(d)) for _ in range(horizons-1))
    def features(self,tokens):
        x=self.emb(tokens)
        aux=[]
        for block in self.blocks:
            x,a=block(x)
            aux.append(a)
        return self.norm(x),torch.stack(aux).mean()
    def objective(self,tokens,weight=.3):
        x,a=self.features(tokens[:,:-1])
        losses=[]
        for i,head in enumerate([nn.Identity(),*self.heads],1):
            n=tokens.size(1)-i
            if n<=0:
                break
            y=head(x[:,:n])@self.emb.weight.T
            losses.append(F.cross_entropy(y.flatten(0,1),tokens[:,i:].flatten()))
        return losses[0]+weight*sum(losses[1:])/max(1,len(losses)-1)+.01*a
def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=MultiTokenLM()
    t=torch.randint(256,(2,33))
    x,_=m.features(t)
    torch.testing.assert_close(x[:,:13],m.features(t[:,:13])[0],atol=5e-5,rtol=5e-5)
    loss=m.objective(t)
    loss.backward()
    for h in m.heads:
        assert h[0].weight.grad.isfinite().all() and h[0].weight.grad.abs().sum()>0
    print("PASS MTP",float(loss.detach()))
if __name__=="__main__":
    smoke()
