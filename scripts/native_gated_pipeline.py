import json
import time

import torch
from native_gated_fcp import recurrent


def pipeline(q,k,v,b,a,s,c):
    n,t,d=k.shape
    pad=(-t)%c
    def pack(x):return torch.nn.functional.pad(x,(0,0,0,pad)).reshape(n,-1,c,d)
    Q,K,V=map(pack,(q,k,v))
    B=torch.nn.functional.pad(b,(0,pad)).reshape(n,-1,c,1)
    A=torch.nn.functional.pad(a,(0,pad),value=1).reshape(n,-1,c)
    log=A.log().cumsum(-1)
    P=log.exp()
    R=(log.unsqueeze(-1)-log.unsqueeze(-2)).clamp_max(0).exp().tril()
    L=torch.eye(c,dtype=k.dtype,device=k.device)+torch.tril(B*(K@K.transpose(-1,-2))*R,-1)
    U,W=torch.linalg.solve_triangular(L,B*torch.cat((V,P.unsqueeze(-1)*K),-1),upper=False,unitriangular=True).split(d,-1)
    G=(Q@K.transpose(-1,-2))*R
    ys=[]
    for j in range(K.shape[1]):
        E=U[:,j]-W[:,j]@s
        ys.append(P[:,j,:,None]*(Q[:,j]@s)+G[:,j]@E)
        s=P[:,j,-1,None,None]*s+K[:,j].transpose(-1,-2)@(R[:,j,-1,:,None]*E)
    return torch.cat(ys,1)[:,:t],s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,257,1025):
            for c in (16,32,64):
                q,k,v=[torch.randn(2,t,32,dtype=torch.float64) for _ in range(3)]
                k=torch.nn.functional.normalize(k,dim=-1)
                b=torch.rand(2,t,dtype=k.dtype)
                a=.85+.15*torch.rand_like(b)
                s=torch.randn(2,32,32,dtype=k.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                def run(fn):
                    start=time.perf_counter()
                    y,h=fn(*args)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                    return (y,h,*g),time.perf_counter()-start
                ref,rt=run(recurrent)
                out,pt=run(lambda *x:pipeline(*x,c))  # noqa: B023
                for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                print(json.dumps({"seed": seed,"length": t,"chunk": c,"speedup": rt/pt}),flush=True)
if __name__=="__main__":main()
