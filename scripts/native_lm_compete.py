"""Matched-budget pilot; synthetic copying, not natural language evidence."""
import torch
from native_lm_bounded import BoundedLM
from torch import nn
from torch.nn import functional as F


class AttentionLM(nn.Module):
    def __init__(self,d=64,layers=2,vocab=256):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(d,4,4*d,batch_first=True,dropout=0,norm_first=True) for _ in range(layers))
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        h=self.emb(x)
        mask=torch.ones(x.size(1),x.size(1),device=x.device,dtype=torch.bool).triu(1)
        for layer in self.layers:
            h=layer(h,src_mask=mask)
        return self.norm(h)@self.emb.weight.T,h.new_zeros(())

def batch(g,n=4):
    x=torch.randint(1,64,(n,8),generator=g)
    return torch.cat((x,torch.zeros(n,1,dtype=torch.long),x),1)

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        m=BoundedLM()
        budget=sum(p.numel() for p in m.parameters())
        width=min(range(16,129,4),key=lambda d:abs(sum(p.numel() for p in AttentionLM(d).parameters())-budget))
        for name,model in (("mom",m),("attention",AttentionLM(width))):
            g=torch.Generator().manual_seed(seed)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for _ in range(100):
                x=batch(g)
                y,a=model(x[:,:-1])
                loss=F.cross_entropy(y[:,8:].reshape(-1,256),x[:,9:].reshape(-1))+.01*a
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                x=batch(torch.Generator().manual_seed(seed+1000),32)
                y,_=model(x[:,:-1])
                acc=(y[:,8:].argmax(-1)==x[:,9:]).float().mean()
            print({"seed": seed,"model": name,"params": sum(p.numel() for p in model.parameters()),"accuracy": float(acc)},flush=True)
if __name__=="__main__":
    main()
