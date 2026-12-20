"""Small unified language model reference, trained from scratch."""
import torch
from native_sparse_mom import SparseMoM
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self,d,window):
        super().__init__()
        self.window=window
        self.norm=nn.LayerNorm(d)
        self.mem=SparseMoM(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(2*d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.SiLU(),nn.Linear(4*d,d))
    def forward(self,x):
        z=self.norm(x)
        m,_,aux=self.mem(z)
        q,k,v=self.qkv(z).chunk(3,-1)
        t=torch.arange(x.size(1),device=x.device)
        delta=t[:,None]-t[None,:]
        mask=(delta>=0)&(delta<self.window)
        a=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask).squeeze(1)
        x=x+self.out(torch.cat((m,a),-1))
        return x+self.ff(x),aux

class NativeLM(nn.Module):
    def __init__(self,d=32,layers=2,vocab=256,window=16):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.blocks=nn.ModuleList(Block(d,window) for _ in range(layers))
        self.norm=nn.LayerNorm(d)
    def forward(self,tokens):
        x=self.emb(tokens)
        aux=[]
        for block in self.blocks:
            x,a=block(x)
            aux.append(a)
        return self.norm(x)@self.emb.weight.T,torch.stack(aux).mean()

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model=NativeLM()
    x=torch.randint(256,(2,24))
    y,a=model(x)
    torch.testing.assert_close(y[:,:12],model(x[:,:12])[0],atol=3e-5,rtol=3e-5)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(3):
        opt.zero_grad()
        y,a=model(x)
        loss=F.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten())+.01*a
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        opt.step()
        print(float(loss.detach()),flush=True)
    print("PASS causal LM optimizer smoke",sum(p.numel() for p in model.parameters()))
if __name__=="__main__":
    smoke()
