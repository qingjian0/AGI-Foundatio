import torch


def update(b,delta,z,k,v,lam):
    _,s,h=torch.linalg.svd(torch.cat((lam**.5*b,k[None])),full_matrices=False)
    loss=s[-1].square()
    return (s[:-1].square()-loss).clamp_min(0).sqrt()[:,None]*h[:-1],lam*delta+loss,lam*z+k[:,None]*v[None,:]
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            k=torch.randn(256,d,dtype=torch.float64)/d**.5
            v=torch.randn_like(k)
            for m in (4,8,16):
                for lam in (.95,.99,1.):
                    b=k.new_zeros(m,d)
                    z=k.new_zeros(d,d)
                    delta=k.new_zeros(())
                    a=z.clone()
                    eye=torch.eye(d,dtype=k.dtype)
                    for x,y in zip(k,v):
                        b,delta,z=update(b,delta,z,x,y,lam)
                        a=lam*a+x[:,None]*x[None,:]
                    e=torch.linalg.eigvalsh(a-b.T@b)
                    assert e.min()>=-1e-8 and e.max()<=delta+1e-8
                    ref=torch.linalg.solve(a+.1*eye,z)
                    for theta in (0.,.5,1.):
                        alpha=.1+theta*delta
                        s=(z-b.T@torch.linalg.solve(alpha*torch.eye(m,dtype=k.dtype)+b@b.T,b@z))/alpha
                        torch.testing.assert_close(s,torch.linalg.solve(b.T@b+alpha*eye,z),atol=1e-8,rtol=1e-8)
                        print({"seed": seed,"d": d,"m": m,"lam": lam,"theta": theta,"error": float((s-ref).norm()/ref.norm())},flush=True)
if __name__=="__main__": main()
