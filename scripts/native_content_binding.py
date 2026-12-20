import torch
from native_dynamic_binding import batch
from torch import nn
from torch.nn.functional import cross_entropy, normalize


class Binder(nn.Module):
    def __init__(self,d=32,w=4,content=True):
        super().__init__()
        self.w=w
        self.content=content
        self.emb=nn.Embedding(130,d)
        self.k=nn.Linear(d,d)
        self.q=nn.Linear(d,d)
        self.v=nn.Linear(d,d)
        self.route=nn.Linear(d,w)
        self.match=nn.Linear(d,d,bias=False)
        self.gate=nn.Linear(d,1)
        self.out=nn.Linear(d,130)
    def forward(self,x):
        h=self.emb(x)
        hist=torch.stack([torch.cat((h.new_zeros(h.size(0),j,h.size(2)),h),1)[:,:h.size(1)] for j in range(1,self.w+1)],2)
        a=self.route(h)
        score=(self.match(h)[:,:,None,:]*hist).sum(-1)/h.size(-1)**.5
        a=a+score*float(self.content)
        valid=torch.arange(x.size(1),device=x.device)[:,None]>=torch.arange(1,self.w+1,device=x.device)
        a=a.masked_fill(~valid,-1e4).softmax(-1)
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
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for content in (False,True):
            torch.manual_seed(seed)
            m=Binder(content=content)
            x=torch.randint(130,(2,17))
            torch.testing.assert_close(m(x)[:,:9],m(x[:,:9]),atol=1e-5,rtol=1e-5)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(600):
                x,y=batch(g,8,4 if step<200 else 8)
                z=m(x)[:,-4:]
                loss=cross_entropy(z.flatten(0,1),y.flatten())
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                for n in (4,8,16,32):
                    x,y=batch(torch.Generator().manual_seed(999),128,n)
                    z=m(x)[:,-4:]
                    print({'seed': seed,'content': content,'n': n,'accuracy': float((z.argmax(-1)==y).float().mean()),'nll': float(cross_entropy(z.flatten(0,1),y.flatten()))},flush=True)
if __name__=='__main__':main()
