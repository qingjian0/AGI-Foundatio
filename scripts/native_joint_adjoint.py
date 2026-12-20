import time

import torch
from native_chunk_pipeline import prepare
from native_triangular_adjoint import Solve


def joint(k,v,b,c):
    n,t,d=k.shape
    K=k.reshape(n,t//c,c,d)
    V=v.reshape(n,t//c,c,d)
    B=b.reshape(n,t//c,c,1)
    L=torch.eye(c,device=k.device,dtype=k.dtype)+torch.tril(B*(K@K.transpose(-1,-2)),-1)
    U,W=Solve.apply(L,B*torch.cat((V,K),-1)).split(d,-1)
    return K,U,W

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (256,1024):
            for c in (16,32,64):
                k=torch.nn.functional.normalize(torch.randn(2,t,32,dtype=torch.float64),dim=-1).requires_grad_()
                v=torch.randn_like(k,requires_grad=True)
                b=torch.rand(2,t,dtype=k.dtype,requires_grad=True)
                args=(k,v,b)
                def run(fn):
                    _,u,w=fn(*args,c)  # noqa: B023
                    grad=torch.autograd.grad(u.square().mean()+w.square().mean(),args)  # noqa: B023
                    return (u,w,*grad)
                ref=run(prepare)
                out=run(joint)
                for a,z in zip(out,ref):torch.testing.assert_close(a,z,atol=1e-9,rtol=1e-9)
                times=[]
                for fn in (prepare,joint):
                    start=time.perf_counter()
                    for _ in range(10):run(fn)
                    times.append((time.perf_counter()-start)/10)
                print({"seed": seed,"length": t,"chunk": c,"reference": times[0],"joint": times[1],"speedup": times[0]/times[1]},flush=True)
if __name__=="__main__":main()
