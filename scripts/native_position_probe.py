"""Copy-learning diagnostic with explicit positions and longer training."""
import torch
from native_lm_bounded import BoundedLM
from native_lm_compete import AttentionLM
from torch import nn
from torch.nn import functional as F


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for mode in ("mom","attention"):
            torch.manual_seed(seed)
            model=BoundedLM() if mode=="mom" else AttentionLM(48)
            pos=nn.Embedding(33,model.emb.embedding_dim)
            # Add position information only to input, preserve tied output weights.
            def hook(module,args,out):
                return out+pos(torch.arange(out.size(1),device=out.device))[None]  # noqa: B023
            model.emb.register_forward_hook(hook)
            opt=torch.optim.AdamW(list(model.parameters())+list(pos.parameters()),lr=.002)
            g=torch.Generator().manual_seed(seed)
            def batch(n,length,g):
                x=torch.randint(1,64,(n,length),generator=g)
                return torch.cat((x,torch.zeros(n,1,dtype=torch.long),x),1)
            for i in range(600):
                length=2 if i<100 else 4 if i<200 else 8
                x=batch(4,length,g)
                y,a=model(x[:,:-1])
                loss=F.cross_entropy(y[:,length:].reshape(-1,256),x[:,length+1:].reshape(-1))+.01*a
                opt.zero_grad()
                loss.backward()
                opt.step()
                if (i+1)%100==0:
                    with torch.no_grad():
                        z=batch(32,length,torch.Generator().manual_seed(seed+1000))
                        p,_=model(z[:,:-1])
                        acc=(p[:,length:].argmax(-1)==z[:,length+1:]).float().mean()
                    print({"seed": seed,"model": mode,"step": i+1,"length": length,"accuracy": float(acc),"loss": float(loss.detach())},flush=True)
if __name__=="__main__":
    main()
