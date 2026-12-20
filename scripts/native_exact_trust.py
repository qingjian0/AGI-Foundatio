import json

import torch
from native_geometry_trust import direction


def exact(k,u,b,cap):
    u=u/(k*u).sum(-1,keepdim=True).clamp_min(1e-12)
    z=u-k
    # In the orthonormal basis (k,z/||z||), A=[[1-b,0],[-b||z||,1]].
    limit=((cap**2-1)*(cap**2-(1-b)**2)).clamp_min(0).sqrt()/cap
    scale=(limit/(b*z.norm(dim=-1,keepdim=True)+1e-12)).clamp(max=1)
    return k+scale*z

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for rho in (0.,.9,.98):
            d,n=32,128
            center=torch.randn(1,d,dtype=torch.float64)
            k=torch.nn.functional.normalize(rho*center+(1-rho**2)**.5*torch.randn(n,d,dtype=center.dtype),dim=-1)
            v=torch.randn(n,d,dtype=k.dtype)
            for cap in (1.01,1.05,1.2):
                for mode in ("triangle","exact"):
                    s=torch.zeros(d,d,dtype=k.dtype)
                    p=torch.zeros(d,dtype=k.dtype)
                    maxnorm=0.
                    for i in range(n):
                        key=k[i:i+1];p=.99*p+key[0].square()
                        b=torch.tensor(.9,dtype=k.dtype)
                        raw=key/(p+.1)
                        u=(exact if mode=="exact" else direction)(key,raw,b,cap)[0]
                        A=torch.eye(d,dtype=k.dtype)-b*u[:,None]*key
                        norm=float(torch.linalg.matrix_norm(A,ord=2))
                        assert norm<=cap+1e-9
                        maxnorm=max(maxnorm,norm)
                        old=key@s
                        s=s+b*u[:,None]*(v[i:i+1]-old)
                        torch.testing.assert_close(v[i:i+1]-key@s,(1-b)*(v[i:i+1]-old),atol=1e-9,rtol=1e-9)
                    print(json.dumps({"seed": seed,"rho": rho,"cap": cap,"mode": mode,"mse": float((k@s-v).square().mean()),"maxnorm": maxnorm}),flush=True)
if __name__=="__main__":main()
