import torch
from torch import nn
from torch.nn.functional import cross_entropy, normalize


class Binder(nn.Module):
    def __init__(self,d=32,w=4,dynamic=True):
        super().__init__()
        self.w=w
        self.dynamic=dynamic
        self.emb=nn.Embedding(130,d)
        self.k=nn.Linear(d,d)
        self.q=nn.Linear(d,d)
        self.v=nn.Linear(d,d)
        self.route=nn.Linear(d,w)
        self.gate=nn.Linear(d,1)
        self.out=nn.Linear(d,130)
    def forward(self,x):
        h=self.emb(x)
        hist=torch.stack([torch.cat((h.new_zeros(h.size(0),j,h.size(2)),h),1)[:,:h.size(1)] for j in range(1,self.w+1)],2)
        a=self.route(h).softmax(-1)
        if not self.dynamic: a=torch.ones_like(a)/self.w
        k=normalize(self.k((hist*a[...,None]).sum(2)),dim=-1)
        q=normalize(self.q(h),dim=-1)
        v=self.v(h)
        g=self.gate(h).sigmoid()
        s=h.new_zeros(h.size(0),h.size(2),h.size(2))
        ys=[]
        for key,query,val,gate in zip(k.unbind(1),q.unbind(1),v.unbind(1),g.unbind(1)):
            ys.append((query[:,None]@s).squeeze(1))
            s=s+gate[:,:,None]*key[:,:,None]*(val-(key[:,None]@s).squeeze(1))[:,None,:]
        return self.out(torch.stack(ys,1))
def batch(g,b,n):
    k=torch.rand(b,64,generator=g).argsort(-1)[:,:n]+1
    v=torch.randint(65,129,(b,n),generator=g)
    gaps=torch.randint(1,5,(b,n,1),generator=g)
    slots=torch.arange(5).view(1,1,5)
    pairs=torch.where(slots==0,k[:,:,None],torch.where(slots==gaps,v[:,:,None],129))
    j=torch.randint(n,(b,4),generator=g)
    return torch.cat((pairs.flatten(1),k.gather(1,j)),1),v.gather(1,j)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for dynamic in (False,True):
            torch.manual_seed(seed)
            m=Binder(dynamic=dynamic)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(600):
                x,y=batch(g,8,4 if step<200 else 8)
                z=m(x)[:,-4:]
                loss=cross_entropy(z.flatten(0,1),y.flatten())
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,y=batch(torch.Generator().manual_seed(999),128,n)
                    z=m(x)[:,-4:]
                    print({'seed': seed,'dynamic': dynamic,'n': n,'accuracy': float((z.argmax(-1)==y).float().mean())},flush=True)
if __name__=='__main__':main()
