"""Cross-layer value residual candidate, not a reproduction of CLVR."""
import torch
from native_lm_bounded import BoundedLM
from torch import nn


class CrossLayerLM(BoundedLM):
    def __init__(self,d=32,layers=2,vocab=256,window=16):
        super().__init__(d,layers,vocab,window)
        self.cross=nn.Parameter(torch.zeros(max(0,layers-1),d))
    def forward(self,tokens):
        x=self.emb(tokens)
        anchor=None
        aux=[]
        for i,block in enumerate(self.blocks):
            if i:
                x=x+self.cross[i-1].tanh()*anchor
            x,a=block(x)
            if i==0:
                anchor=x
            aux.append(a)
        return self.norm(x)@self.emb.weight.T,torch.stack(aux).mean()

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    base=BoundedLM()
    model=CrossLayerLM()
    missing,unexpected=model.load_state_dict(base.state_dict(),strict=False)
    assert missing==["cross"] and not unexpected
    x=torch.randint(256,(2,24))
    y,a=model(x)
    torch.testing.assert_close(y,base(x)[0])
    (y.square().mean()+.01*a).backward()
    assert model.cross.grad.isfinite().all() and model.cross.grad.abs().sum()>0
    with torch.no_grad():
        model.cross.fill_(.3)
        torch.testing.assert_close(model(x)[0][:,:12],model(x[:,:12])[0],atol=5e-5,rtol=5e-5)
    print("PASS cross-layer zero-gate equivalence, gradients and causality")
if __name__=="__main__":
    smoke()
