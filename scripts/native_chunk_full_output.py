import time

import torch
from native_chunk_pipeline import prepare


def recurrent(q,k,v,b,s):
    ys=[]
    for i in range(k.shape[1]):
        a=k[:,i]
        s=s+b[:,i,None,None]*a[:,:,None]*(v[:,i]-(a[:,None]@s).squeeze(1))[:,None,:]
        ys.append((q[:,i,None]@s).squeeze(1))
    return torch.stack(ys,1),s

def parallel(q,k,v,b,s,c):
    n,t,d=k.shape
    pad=(-t)%c
    if pad:
        q,k,v=[torch.nn.functional.pad(x,(0,0,0,pad)) for x in (q,k,v)]
        b=torch.nn.functional.pad(b,(0,pad))
    K,U,W=prepare(k,v,b,c)
    Q=q.reshape(n,-1,c,d)
    G=torch.tril(Q@K.transpose(-1,-2))
    ys=[]
    for j in range(K.shape[1]):
        E=U[:,j]-W[:,j]@s
        ys.append(Q[:,j]@s+G[:,j]@E)
        s=s+K[:,j].transpose(-1,-2)@E
    return torch.cat(ys,1)[:,:t],s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,256,1025):
            q,k,v=[torch.randn(2,t,32,dtype=torch.float64) for _ in range(3)]
            k=torch.nn.functional.normalize(k,dim=-1)
            b=torch.rand(2,t,dtype=k.dtype)
            s=torch.randn(2,32,32,dtype=k.dtype)
            args=tuple(x.requires_grad_() for x in (q,k,v,b,s))
            start=time.perf_counter()
            y,z=recurrent(*args)
            rg=torch.autograd.grad(y.square().mean()+z.square().mean(),args)
            base=time.perf_counter()-start
            for c in (8,16,32,64):
                start=time.perf_counter()
                a,h=parallel(*args,c)
                ag=torch.autograd.grad(a.square().mean()+h.square().mean(),args)
                elapsed=time.perf_counter()-start
                torch.testing.assert_close(a,y,atol=1e-8,rtol=1e-8)
                torch.testing.assert_close(h,z,atol=1e-8,rtol=1e-8)
                for x,w in zip(ag,rg):torch.testing.assert_close(x,w,atol=1e-8,rtol=1e-8)
                prefix,_=parallel(q[:,:t//2],k[:,:t//2],v[:,:t//2],b[:,:t//2],s,c)
                torch.testing.assert_close(prefix,a[:,:t//2],atol=1e-8,rtol=1e-8)
                print({"seed": seed,"length": t,"chunk": c,"seconds": elapsed,"baseline": base,"speedup": base/elapsed},flush=True)
if __name__=="__main__":main()
