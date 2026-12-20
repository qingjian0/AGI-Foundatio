import json
import time

import torch
from native_gated_pipeline import pipeline


def scan(A,Z):
    n=A.shape[1]
    if n==1:return A,Z
    m=n//2
    ae,ao=A[:,:2*m:2],A[:,1:2*m:2]
    ze,zo=Z[:,:2*m:2],Z[:,1:2*m:2]
    ap,zp=scan(ao@ae,ao@ze+zo)
    prevA=torch.cat((torch.eye(A.shape[-1],device=A.device,dtype=A.dtype).expand_as(A[:,:1]),ap),1)[:,:m]
    prevZ=torch.cat((torch.zeros_like(Z[:,:1]),zp),1)[:,:m]
    aa=torch.stack((ae@prevA,ap),2).flatten(1,2)
    zz=torch.stack((ae@prevZ+ze,zp),2).flatten(1,2)
    if n%2:
        aa=torch.cat((aa,A[:,-1:]@aa[:,-1:]),1)
        zz=torch.cat((zz,A[:,-1:]@zz[:,-1:]+Z[:,-1:]),1)
    return aa,zz

def parallel(q,k,v,b,a,s,c):
    n,t,d=k.shape
    pad=(-t)%c
    def pack(x):return torch.nn.functional.pad(x,(0,0,0,pad)).reshape(n,-1,c,d)
    Q,K,V=map(pack,(q,k,v))
    B=torch.nn.functional.pad(b,(0,pad)).reshape(n,-1,c,1)
    log=torch.nn.functional.pad(a,(0,pad),value=1).reshape(n,-1,c).log().cumsum(-1)
    P=log.exp()
    R=(log.unsqueeze(-1)-log.unsqueeze(-2)).clamp_max(0).exp().tril()
    L=torch.eye(c,dtype=k.dtype,device=k.device)+torch.tril(B*(K@K.transpose(-1,-2))*R,-1)
    U,W=torch.linalg.solve_triangular(L,B*torch.cat((V,P.unsqueeze(-1)*K),-1),upper=False,unitriangular=True).split(d,-1)
    H=K.transpose(-1,-2)*R[:,:,-1,None,:]
    A=P[:,:,-1,None,None]*torch.eye(d,dtype=k.dtype,device=k.device)-H@W
    Z=H@U
    aa,zz=scan(A,Z)
    states=aa@s[:,None]+zz
    prev=torch.cat((s[:,None],states[:,:-1]),1)
    E=U-W@prev
    y=P.unsqueeze(-1)*(Q@prev)+((Q@K.transpose(-1,-2))*R)@E
    return y.reshape(n,-1,d)[:,:t],states[:,-1]

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,257,1025):
            for c in (16,32,64):
                q,k,v=[torch.randn(2,t,32,dtype=torch.float64) for _ in range(3)]
                k=torch.nn.functional.normalize(k,dim=-1)
                b=torch.rand(2,t,dtype=k.dtype);a=.85+.15*torch.rand_like(b)
                s=torch.randn(2,32,32,dtype=k.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                def run(fn):
                    start=time.perf_counter()
                    y,h=fn(*args,c)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                    return (y,h,*g),time.perf_counter()-start
                ref,rt=run(pipeline);out,pt=run(parallel)
                for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                print(json.dumps({"seed": seed,"length": t,"chunk": c,"speedup": rt/pt}),flush=True)
if __name__=="__main__":main()
