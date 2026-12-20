import time

import torch


def sequential(k,v,b,s):
    for i in range(k.shape[1]):
        a=k[:,i]
        s=s+b[:,i,None,None]*a[:,:,None]*(v[:,i]-(a[:,None]@s).squeeze(1))[:,None,:]
    return s

def prepare(k,v,b,c):
    n,t,d=k.shape
    K=k.reshape(n,t//c,c,d)
    V=v.reshape(n,t//c,c,d)
    B=b.reshape(n,t//c,c,1)
    L=torch.eye(c,device=k.device,dtype=k.dtype)+torch.tril(B*(K@K.transpose(-1,-2)),-1)
    U=torch.linalg.solve_triangular(L,B*V,upper=False,unitriangular=True)
    W=torch.linalg.solve_triangular(L,B*K,upper=False,unitriangular=True)
    return K,U,W

def propagate(K,U,W,s):
    for j in range(K.shape[1]):
        s=s+K[:,j].transpose(-1,-2)@(U[:,j]-W[:,j]@s)
    return s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (64,256,1024):
            k=torch.nn.functional.normalize(torch.randn(2,t,32,dtype=torch.float64),dim=-1).requires_grad_()
            v=torch.randn_like(k,requires_grad=True)
            b=torch.rand(2,t,dtype=k.dtype,requires_grad=True)
            s=torch.randn(2,32,32,dtype=k.dtype,requires_grad=True)
            args=(k,v,b,s)
            start=time.perf_counter()
            ref=sequential(*args)
            rg=torch.autograd.grad(ref.square().mean(),args)
            baseline=time.perf_counter()-start
            for c in (8,16,32,64):
                start=time.perf_counter()
                K,U,W=prepare(k,v,b,c)
                prep=time.perf_counter()-start
                out=propagate(K,U,W,s)
                grad=torch.autograd.grad(out.square().mean(),args)
                elapsed=time.perf_counter()-start
                torch.testing.assert_close(out,ref,atol=1e-8,rtol=1e-8)
                for a,z in zip(grad,rg):torch.testing.assert_close(a,z,atol=1e-8,rtol=1e-8)
                print({"seed": seed,"length": t,"chunk": c,"prepare_seconds": prep,"total_seconds": elapsed,"sequential_seconds": baseline},flush=True)
if __name__=="__main__":main()
