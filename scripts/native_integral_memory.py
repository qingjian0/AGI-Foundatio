import torch
from native_decoupled_head import Memory
from torch import nn
from torch.nn.functional import normalize


class IntegralMemory(Memory):
    def __init__(self,d=32,heads=4):
        super().__init__(d,heads,True)
        self.control=nn.Linear(d,2*heads)
    def forward(self,x,state=None):
        b,t,d=x.shape
        q,k,v,a,e,w=self.proj(x).float().reshape(b,t,6,self.h,self.p).unbind(2)
        q,k=normalize(q,dim=-1),normalize(k,dim=-1)
        a,e,w=a.sigmoid(),e.sigmoid(),w.sigmoid()
        decay,mix=self.control(x).float().reshape(b,t,2,self.h).sigmoid().unbind(2)
        s,h=(x.new_zeros(b,self.h,self.p,self.p,dtype=torch.float32),x.new_zeros(b,self.h,self.p,self.p,dtype=torch.float32)) if state is None else state
        out=[]
        for i in range(t):
            u=e[:,i].sqrt()*k[:,i]
            s=s*a[:,i,:,None,:]
            s=s-u[...,None]*(u[...,None]*s).sum(-2,keepdim=True)
            s=s+k[:,i,...,None]*(w[:,i]*v[:,i])[...,None,:]
            g=decay[:,i,:,None,None]
            h=g*h+(1-g)*s
            z=mix[:,i,:,None,None]
            out.append((q[:,i,...,None]*((1-z)*s+z*h)).sum(-2).reshape(b,d))
        return torch.stack(out,1),(s,h)

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for heads in (1,4,8):
            torch.manual_seed(seed)
            m=IntegralMemory(32,heads)
            x=torch.randn(2,65,32,requires_grad=True)
            y,s=m(x)
            for size in (1,7,16,32):
                st=None;out=[]
                for z in x.split(size,1):
                    a,st=m(z,st);out.append(a)
                torch.testing.assert_close(torch.cat(out,1),y,atol=3e-5,rtol=3e-5)
                for a,b in zip(st,s):torch.testing.assert_close(a,b)
            y.square().mean().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
            print({"seed": seed,"heads": heads,"state_bytes": sum(z.numel()*4 for z in s)},flush=True)
if __name__=="__main__":main()
