import json
import time

import torch
from native_gated_block_scan import parallel
from torch.utils.checkpoint import checkpoint


def run(q,k,v,b,a,s,c=32,blocks=8,remat=True):
    ys=[]
    for i in range(0,q.shape[1],c*blocks):
        j=i+c*blocks
        args=(q[:,i:j],k[:,i:j],v[:,i:j],b[:,i:j],a[:,i:j],s)
        def fn(*x):return parallel(*x,c)
        y,s=checkpoint(fn,*args,use_reentrant=False) if remat else fn(*args)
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
                for blocks in (4,16):
                    ref=None
                    for remat in (False,True):
                        saved=0
                        def pack(x):
                            nonlocal saved
                            saved+=x.numel()*x.element_size()
                            return x
                        start=time.perf_counter()
                        with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
                            y,h=run(*args,blocks=blocks,remat=remat)
                            loss=y.square().mean()+h.square().mean()
                        g=torch.autograd.grad(loss,args)
                        out=(y,h,*g)
                        if ref is None:ref=out
                        else:
                            for x,z in zip(ref,out):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                        print(json.dumps({"seed": seed,"dim": d,"length": t,"blocks": blocks,"remat": remat,"saved_tensor_bytes": saved,"seconds": time.perf_counter()-start}),flush=True)
if __name__=="__main__":main()
