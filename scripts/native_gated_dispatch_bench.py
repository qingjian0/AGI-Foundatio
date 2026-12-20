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
        for d in (16,32,64):
            for t in (128,1024,4096):
                for c in (32,64):
                    q,k,v=[torch.randn(1,t,d,dtype=torch.float64) for _ in range(3)]
                    k=torch.nn.functional.normalize(k,dim=-1)
                    b=torch.rand(1,t,dtype=k.dtype)
                    a=.95+.05*torch.rand_like(b)
                    s=torch.randn(1,d,d,dtype=k.dtype)
                    args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                    funcs=[("chunk",chunk),("pipeline",pipeline),("scan",parallel)]
                    def run(fn):
                        start=time.perf_counter()
                        y,h=fn(*args,c)  # noqa: B023
                        g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                        return (y,h,*g),time.perf_counter()-start
                    ref,_=run(chunk)
                    times={name:[] for name,_ in funcs}
                    for repeat in range(4):
                        for name,fn in funcs[repeat%3:]+funcs[:repeat%3]:
                            out,dt=run(fn)
                            for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                            if repeat:times[name].append(dt)
                    med={name:statistics.median(v) for name,v in times.items()}
                    print(json.dumps({"seed": seed,"dim": d,"length": t,"chunk": c,"seconds": med,"winner": min(med,key=med.get)}),flush=True)
if __name__=="__main__":main()
