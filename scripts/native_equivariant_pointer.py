import torch
from torch import nn


class Pointer(nn.Module):
    def __init__(self,identity):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1))
        self.identity=identity
    def forward(self,e,s,depth):
        _b,n=e.shape
        p=nn.functional.one_hot(s,n).float()
        ys=[]
        for _ in range(depth):
            f=torch.stack((p,1-p),-1)
            a=self.score(f).squeeze(-1)
            if self.identity:a=a+4*p
            a=a.softmax(-1)
            r=torch.zeros_like(p).scatter_add(1,e,a)
            y=r.clamp_min(1e-12).log()
            ys.append(y)
            p=r
        return torch.stack(ys,1)
def batch(g,b,n,d):
    e=torch.rand(b,n,generator=g).argsort(-1)
    s=torch.randint(n,(b,),generator=g)
    t=[];x=s
    for _ in range(d):
        x=e.gather(1,x[:,None]).squeeze(1);t.append(x)
    return e,s,torch.stack(t,1)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43,71,101):
        for identity in (False,True):
            torch.manual_seed(seed);m=Pointer(identity)
            opt=torch.optim.AdamW(m.parameters(),lr=.01)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(400):
                d=1+step%4;e,s,t=batch(g,32,32,d)
                y=m(e,s,d)
                loss=nn.functional.nll_loss(y.flatten(0,1),t.flatten())
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for n in (32,64,128,256):
                    for d in (4,16,64):
                        e,s,t=batch(torch.Generator().manual_seed(999),128,n,d)
                        y=m(e,s,d)
                        p=y.argmax(-1)
                        print({'seed': seed,'identity': identity,'n': n,'depth': d,'path': float((p==t).all(-1).float().mean()),'nll': float(nn.functional.nll_loss(y.flatten(0,1),t.flatten())),'confidence': float(y.exp().amax(-1)[:,-1].mean())},flush=True)
if __name__=='__main__':main()
