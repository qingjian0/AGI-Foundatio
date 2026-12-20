import json

import torch


def direction(k,u,b,cap):
    u=u/(k*u).sum(-1,keepdim=True).clamp_min(1e-12)
    z=u-k
    # Triangle inequality: ||I-beta*u*k^T|| <= 1+beta*||z||
    scale=((cap-1)/(b*z.norm(dim=-1,keepdim=True)+1e-12)).clamp(max=1)
    return k+scale*z

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for rho in (.0,.9,.98):
            torch.manual_seed(seed)
            d,n=32,128
            center=torch.randn(1,d,dtype=torch.float64)
            k=torch.nn.functional.normalize(rho*center+(1-rho**2)**.5*torch.randn(n,d,dtype=center.dtype),dim=-1)
            v=torch.randn(n,d,dtype=k.dtype)
            for cap in (1.,1.01,1.05,1.2,100.):
                s=torch.zeros(d,d,dtype=k.dtype)
                p=torch.zeros(d,dtype=k.dtype)
                maxnorm=0.
                for i in range(n):
                    key=k[i:i+1]
                    p=.99*p+key[0].square()
                    b=torch.tensor(.9,dtype=k.dtype)
                    u=direction(key,key/(p+.1),b,cap)[0]
                    A=torch.eye(d,dtype=k.dtype)-b*u[:,None]*key
                    norm=float(torch.linalg.matrix_norm(A,ord=2))
                    assert norm<=cap+1e-9
                    maxnorm=max(maxnorm,norm)
                    old=key@s
                    s=s+b*u[:,None]*(v[i:i+1]-old)
                    torch.testing.assert_close(v[i:i+1]-key@s,(1-b)*(v[i:i+1]-old),atol=1e-9,rtol=1e-9)
                mse=float((k@s-v).square().mean())
                print(json.dumps({"seed": seed,"rho": rho,"cap": cap,"mse": mse,"max_transition_norm": maxnorm}),flush=True)
if __name__=="__main__":main()
