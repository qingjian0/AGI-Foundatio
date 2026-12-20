import json
import time

import torch
from native_gated_block_scan import parallel
from native_gated_fcp import chunk


def segmented(q,k,v,b,a,s,c=32,blocks=8):
    ys=[]
    for i in range(0,q.shape[1],c*blocks):
        j=i+c*blocks
        y,s=parallel(q[:,i:j],k[:,i:j],v[:,i:j],b[:,i:j],a[:,i:j],s,c)
        ys.append(y)
    return torch.cat(ys,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,64):
            for t in (257,4097):
                q,k,v=[torch.randn(1,t,d,dtype=torch.float64) for _ in range(3)]
                k=torch.nn.functional.normalize(k,dim=-1)
                b=torch.rand(1,t,dtype=k.dtype);a=.95+.05*torch.rand_like(b)
                s=torch.randn(1,d,d,dtype=k.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                def run(fn):
                    start=time.perf_counter()
                    y,h=fn(*args)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                    return (y,h,*g),time.perf_counter()-start
                ref,_=run(lambda *x:chunk(*x,32))
                for blocks in (2,8,32,256):
                    out,dt=run(lambda *x:segmented(*x,32,blocks))  # noqa: B023
                    for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                    print(json.dumps({"seed": seed,"dim": d,"length": t,"blocks": blocks,"seconds": dt}),flush=True)
if __name__=="__main__":main()
