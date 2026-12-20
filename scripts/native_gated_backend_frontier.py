import json
import statistics
import time

import torch
from native_gated_block_scan import parallel
from native_gated_fcp import chunk
from native_gated_pipeline import pipeline


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (8,32,64):
            for t in (128,1024,4096):
                for c in (32,64):
                    q,k,v=[torch.randn(2,t,d,dtype=torch.float64) for _ in range(3)]
                    k=torch.nn.functional.normalize(k,dim=-1)
                    b=torch.rand(2,t,dtype=k.dtype)
                    a=.85+.15*torch.rand_like(b)
                    s=torch.randn(2,d,d,dtype=k.dtype)
                    args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                    ref=None
                    for name,fn in (("chunk",chunk),("pipeline",pipeline),("scan",parallel)):
                        times=[]
                        for repeat in range(4):
                            start=time.perf_counter()
                            y,h=fn(*args,c)
                            g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)
                            times.append(time.perf_counter()-start)
                        out=(y,h,*g)
                        if ref is None:ref=out
                        else:
                            for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                        print(json.dumps({"seed": seed,"dim": d,"length": t,"chunk": c,"mode": name,"seconds": statistics.median(times[1:])}),flush=True)
if __name__=="__main__":main()
