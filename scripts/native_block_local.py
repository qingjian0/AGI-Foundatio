import time

import torch
from torch.nn import functional as F


def local(q,k,v,w,block=128):
    t=q.shape[-2]
    out=[]
    for a in range(0,t,block):
        z=min(t,a+block)
        s=max(0,a-w+1)
        i=torch.arange(a,z,device=q.device)[:,None]
        j=torch.arange(s,z,device=q.device)[None,:]
        mask=(i>=j)&(i-j<w)
        out.append(F.scaled_dot_product_attention(q[...,a:z,:],k[...,s:z,:],v[...,s:z,:],attn_mask=mask))
    return torch.cat(out,-2)

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,257,1025):
            for w in (16,64):
                args=tuple(torch.randn(2,4,t,16,dtype=torch.float64,requires_grad=True) for _ in range(3))
                p=torch.arange(t)
                mask=(p[:,None]>=p[None,:])&(p[:,None]-p[None,:]<w)
                ref=F.scaled_dot_product_attention(*args,attn_mask=mask)
                rg=torch.autograd.grad(ref.square().mean(),args)
                for b in (32,128):
                    start=time.perf_counter()
                    y=local(*args,w,b)
                    grad=torch.autograd.grad(y.square().mean(),args)
                    elapsed=time.perf_counter()-start
                    torch.testing.assert_close(y,ref,atol=1e-9,rtol=1e-9)
                    for x,z in zip(grad,rg):torch.testing.assert_close(x,z,atol=1e-9,rtol=1e-9)
                    print({"seed": seed,"length": t,"window": w,"block": b,"seconds": elapsed,"max_mask_elements": min(t,b)*min(t,b+w-1)},flush=True)
if __name__=="__main__":main()
