"""Rotary position reference for local attention with streaming offsets."""
import torch
from native_window_attention import local


def rope(x,offset=0,base=10000.):
    d=x.size(-1)
    assert d%2==0
    freq=base**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    theta=torch.arange(offset,offset+x.size(-2),device=x.device,dtype=torch.float32)[:,None]*freq
    a,b=x.float()[...,0::2],x.float()[...,1::2]
    c,s=theta.cos(),theta.sin()
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2).to(x.dtype)

def smoke():
    torch.manual_seed(17)
    q,k,v=[torch.randn(2,65,32,requires_grad=True) for _ in range(3)]
    torch.testing.assert_close(rope(q).norm(dim=-1),q.norm(dim=-1))
    y=local(rope(q),rope(k),v,16)
    z=local(rope(q,100),rope(k,100),v,16)
    torch.testing.assert_close(y,z,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(rope(q)[:,17:],rope(q[:,17:],17))
    y.square().mean().backward()
    assert all(x.grad.isfinite().all() for x in (q,k,v))
    print("PASS rotary relative shift and gradient checks")
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
