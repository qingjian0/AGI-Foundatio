import torch
from native_recursive_reason import batch
from torch import nn


class Pointer(nn.Module):
    def __init__(self,d=32):
        super().__init__()
        self.emb=nn.Embedding(32,d)
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(d,d)
        self.out=nn.Linear(d,32)
    def forward(self,e,s,depth,hard):
        h=self.emb(s);keys=self.k(self.emb.weight);v=self.emb(e);ys=[]
        for _ in range(depth):
            a=(self.q(h)@keys.T/keys.size(-1)**.5).softmax(-1)
            y=self.out(torch.bmm(a[:,None],v).squeeze(1));ys.append(y)
            p=y.softmax(-1)
            if hard:
                z=nn.functional.one_hot(p.argmax(-1),32).to(p.dtype)
                p=p+(z-p).detach()
            h=p@self.emb.weight
        return torch.stack(ys,1)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for hard in (False,True):
            torch.manual_seed(seed);m=Pointer()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(1000):
                d=1+step%4;e,s,t=batch(g,32,d)
                y=m(e,s,d,hard)
                loss=nn.functional.cross_entropy(y.flatten(0,1),t.flatten())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for d in (1,4,8,16,32,64):
                    e,s,t=batch(torch.Generator().manual_seed(999),512,d)
                    p=m(e,s,d,hard).argmax(-1)
                    print({'seed': seed,'hard': hard,'depth': d,'final': float((p[:,-1]==t[:,-1]).float().mean()),'path': float((p==t).all(-1).float().mean())},flush=True)
if __name__=='__main__':main()
