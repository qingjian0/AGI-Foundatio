"""Dense affine scan correctness reference, not an optimized training kernel."""
import torch
from native_stable_delta import step
from torch.nn import functional as F


def transitions(k,v,d,b,w):
    k=F.normalize(k.float(),dim=-1)
    u=b.sqrt()*k
    r=(1-d.square()).clamp_min(0).sqrt()*(k-u)
    eye=torch.eye(k.size(-1),device=k.device)
    a=(eye-u[..., :,None]*u[...,None,:])*d[...,None,:]
    z=(u+r)[..., :,None]*(w*v)[...,None,:]
    return a,z

def scan(a,z):
    # Inclusive Hillis-Steele scan of affine maps, chronological composition.
    stride=1
    while stride<a.size(1):
        right=a[:,stride:]
        z=torch.cat((z[:,:stride],right@z[:,:-stride]+z[:,stride:]),1)
        a=torch.cat((a[:,:stride],right@a[:,:-stride]),1)
        stride*=2
    return a,z

def smoke():
    torch.manual_seed(17)
    for n in (1,7,32,65):
        k,v=torch.randn(2,n,16),torch.randn(2,n,16)
        d=.95+.05*torch.rand_like(k)
        b,w=torch.rand_like(k),torch.rand_like(k)
        s=torch.randn(2,16,16)
        initial=s.clone()
        expected=[]
        for t in range(n):
            s=step(s,k[:,t],v[:,t],d[:,t],b[:,t],w[:,t])
            expected.append(s)
        a,z=scan(*transitions(k,v,d,b,w))
        torch.testing.assert_close(a@initial[:,None]+z,torch.stack(expected,1),atol=2e-5,rtol=2e-5)
        print("PASS affine scan",n)
if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()
