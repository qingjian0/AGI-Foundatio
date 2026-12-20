"""Independent depth-mixture objective pilot, inspired by arXiv:2612.14712."""
import torch
from native_omega_core import OmegaLM
from torch.nn import functional as F


class MixtureLM(OmegaLM):
    def forward(self,tokens):
        x=self.emb(tokens)
        aux=[]
        anchor=x
        for i,block in enumerate(self.blocks):
            if i:
                x=x+self.cross[i-1].tanh()*anchor
            x,a=block(x)
            if i==0:
                anchor=x
            aux.append(a)
        rem=torch.zeros_like(x[...,:1])
        terms=[]
        depth=torch.zeros_like(rem)
        for i in range(self.steps):
            x=x+self.refine(x)
            gate=self.halt(x).float()
            logw=rem if i==self.steps-1 else rem+F.logsigmoid(gate)
            rem=rem+F.logsigmoid(-gate)
            logp=F.log_softmax((self.norm(x)@self.emb.weight.T).float(),dim=-1)
            terms.append(logp+logw)
            depth=depth+logw.exp()*(i+1)
        return torch.logsumexp(torch.stack(terms),dim=0),torch.stack(aux).mean()+.001*depth.mean()

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=MixtureLM()
    x=torch.randint(256,(2,33))
    p,a=m(x[:,:-1])
    torch.testing.assert_close(p.logsumexp(-1),torch.zeros_like(p[...,0]),atol=2e-5,rtol=0)
    torch.testing.assert_close(p[:,:13],m(x[:,:13])[0],atol=5e-5,rtol=5e-5)
    loss=F.nll_loss(p.reshape(-1,256),x[:,1:].reshape(-1))+a
    loss.backward()
    assert m.halt.weight.grad.isfinite().all() and m.halt.weight.grad.abs().sum()>0
    print("PASS depth mixture",float(loss.detach()))
if __name__=="__main__":
    smoke()
