import json
import statistics
import time

import torch
from native_gated_block_scan import parallel
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)


def execute(args,c,blocks,mode):
    q,k,v,b,a,s=args
    ys=[]
    for i in range(0,q.shape[1],c*blocks):
        j=i+c*blocks
        inputs=(q[:,i:j],k[:,i:j],v[:,i:j],b[:,i:j],a[:,i:j],s)
        def fn(*x):return parallel(*x,c)
        def policy(ctx,op,*args,**kwargs):
            name=str(op)
            save=("linalg_solve_triangular" in name or (mode=="matmul" and ("aten.bmm" in name or "aten.mm." in name)))
            return CheckpointPolicy.MUST_SAVE if save else CheckpointPolicy.PREFER_RECOMPUTE
        if mode=="none":y,s=fn(*inputs)
        elif mode=="full":y,s=checkpoint(fn,*inputs,use_reentrant=False)
        else:y,s=checkpoint(fn,*inputs,use_reentrant=False,context_fn=lambda:create_selective_checkpoint_contexts(policy))
        ys.append(y)
    return torch.cat(ys,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,64):
            for t in (1025,4097):
                q,k,v=[torch.randn(1,t,d,dtype=torch.float64) for _ in range(3)]
                k=torch.nn.functional.normalize(k,dim=-1)
                b=torch.rand(1,t,dtype=k.dtype);a=.95+.05*torch.rand_like(b)
                s=torch.randn(1,d,d,dtype=k.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                ref=None
                for mode in ("none","full","solve","matmul"):
                    times=[]
                    for repeat in range(4):
                        start=time.perf_counter()
                        y,h=execute(args,32,16,mode)
                        g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)
                        times.append(time.perf_counter()-start)
                    out=(y,h,*g)
                    if ref is None:ref=out
                    else:
                        for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                    print(json.dumps({"seed": seed,"dim": d,"length": t,"mode": mode,"seconds": statistics.median(times[1:])}),flush=True)
if __name__=="__main__":main()
