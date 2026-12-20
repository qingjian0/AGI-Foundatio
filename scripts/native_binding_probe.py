import torch
from torch import nn
from torch.nn.functional import cross_entropy, normalize


class Binding(nn.Module):
    def __init__(self,shift):
        super().__init__()
        self.shift=shift
        self.emb=nn.Embedding(129,32)
        self.k=nn.Linear(32,32)
        self.q=nn.Linear(32,32)
        self.v=nn.Linear(32,32)
        self.g=nn.Linear(64,1)
        self.out=nn.Linear(32,129)
    def forward(self,x):
        h=self.emb(x)
        prev=torch.cat((torch.zeros_like(h[:,:1]),h[:,:-1]),1)
        k=normalize(self.k(prev if self.shift else h),dim=-1)
        q=normalize(self.q(h),dim=-1)
        v=self.v(h)
        g=self.g(torch.cat((prev,h),-1)).sigmoid()
        s=h.new_zeros(len(x),32,32)
        ys=[]
        for a,b,c,w in zip(k.unbind(1),v.unbind(1),q.unbind(1),g.unbind(1)):
            ys.append((c[:,None]@s).squeeze(1))
            s=s+w[:,:,None]*a[:,:,None]*(b-(a[:,None]@s).squeeze(1))[:,None,:]
        return self.out(torch.stack(ys,1))
def batch(g,b,n):
    k=torch.rand(b,64,generator=g).argsort(-1)[:,:n]+1
    v=torch.randint(65,129,(b,n),generator=g)
    j=torch.randint(n,(b,4),generator=g)
    x=torch.cat((torch.stack((k,v),-1).flatten(1),torch.stack((k.gather(1,j),torch.zeros_like(j)),-1).flatten(1)),1)
    return x,v.gather(1,j)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for shift in (False,True):
            torch.manual_seed(seed)
            m=Binding(shift)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(600):
                x,y=batch(g,8,4 if step<200 else 8)
                opt.zero_grad()
                z=m(x)[:,-8::2]
                loss=cross_entropy(z.flatten(0,1),y.flatten())
                loss.backward()
                opt.step()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,y=batch(torch.Generator().manual_seed(999),128,n)
                    z=m(x)[:,-8::2]
                    print({"seed": seed,"shift": shift,"n": n,"accuracy": float((z.argmax(-1)==y).float().mean())},flush=True)
if __name__=="__main__": main()
