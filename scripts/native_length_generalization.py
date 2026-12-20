import torch
from native_lm_bounded import BoundedLM
from native_rope_lm import RotaryLM
from torch import nn
from torch.nn import functional as F


def batch(n,l,g):
    x=torch.randint(1,64,(n,l),generator=g)
    return torch.cat((x,torch.zeros(n,1,dtype=torch.long),x),1)

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for mode in ("absolute","rotary"):
            torch.manual_seed(seed)
            m=BoundedLM() if mode=="absolute" else RotaryLM()
            extra=[]
            if mode=="absolute":
                pos=nn.Embedding(129,m.emb.embedding_dim)
                m.emb.register_forward_hook(lambda mod,args,out:out+pos(torch.arange(out.size(1)))[None])  # noqa: B023
                extra=list(pos.parameters())
            opt=torch.optim.AdamW(list(m.parameters())+extra,lr=.002)
            g=torch.Generator().manual_seed(seed)
            for i in range(600):
                l=2 if i<100 else 4 if i<200 else 8
                x=batch(4,l,g)
                y,a=m(x[:,:-1])
                loss=F.cross_entropy(y[:,l:].reshape(-1,256),x[:,l+1:].reshape(-1))+.01*a
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                for l in (2,4,8,12,16,24,32,64):
                    x=batch(32,l,torch.Generator().manual_seed(seed+1000))
                    y,_=m(x[:,:-1])
                    acc=(y[:,l:].argmax(-1)==x[:,l+1:]).float().mean()
                    print({"seed": seed,"mode": mode,"length": l,"accuracy": float(acc)},flush=True)
if __name__=="__main__":
    main()
