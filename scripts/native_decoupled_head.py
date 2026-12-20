import torch
from torch import nn
from torch.nn.functional import normalize


class Memory(nn.Module):
    def __init__(self,d=64,heads=4,independent=True):
        super().__init__()
        self.h=heads
        self.p=d//heads
        self.independent=independent
        self.proj=nn.Linear(d,6*d)
    def forward(self,x,state=None):
        b,t,d=x.shape
        q,k,v,a,e,w=self.proj(x).float().reshape(b,t,6,self.h,self.p).unbind(2)
        q,k=normalize(q,dim=-1),normalize(k,dim=-1)
        a,e,w=a.sigmoid(),e.sigmoid(),w.sigmoid()
        if not self.independent:w=e
        s=x.new_zeros(b,self.h,self.p,self.p,dtype=torch.float32) if state is None else state
        out=[]
        for i in range(t):
            u=e[:,i].sqrt()*k[:,i]
            s=s*a[:,i,:,None,:]
            s=s-u[...,None]*(u[...,None]*s).sum(-2,keepdim=True)
            s=s+k[:,i,...,None]*(w[:,i]*v[:,i])[...,None,:]
            out.append((q[:,i,...,None]*s).sum(-2).reshape(b,d))
        return torch.stack(out,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for h in (1,4,8):
            for independent in (False,True):
                torch.manual_seed(seed)
                m=Memory(heads=h,independent=independent)
                x=torch.randn(2,65,64)
                y,s=m(x)
                state=None;out=[]
                for z in x.split(7,dim=1):
                    a,state=m(z,state);out.append(a)
                torch.testing.assert_close(torch.cat(out,1),y,atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(state,s,atol=2e-5,rtol=2e-5)
                y.square().mean().backward()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
                print({"seed": seed,"heads": h,"independent": independent,"state_bytes": s.numel()*4,"params": sum(p.numel() for p in m.parameters())},flush=True)
if __name__=="__main__":main()
