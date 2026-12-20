import torch


def update(r,z,k,v,lam):
    scale=lam.sqrt()
    q,rnew=torch.linalg.qr(torch.cat((scale*r,k[None]),0),mode="reduced")
    return rnew,q.T@torch.cat((scale*z,v[None]),0)
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32,64):
            k=torch.randn(512,d,dtype=torch.float64)
            k[:,1]=k[:,0]+.0001*k[:,1]
            v=torch.randn_like(k)
            for decay in (.99,.999,1.):
                r=.1*torch.eye(d,dtype=k.dtype)
                z=torch.zeros_like(r)
                a=r.clone()
                b=z.clone()
                for i,(x,y) in enumerate(zip(k,v)):
                    lam=torch.tensor(decay,dtype=k.dtype)
                    r,z=update(r,z,x,y,lam)
                    a=torch.cat((lam.sqrt()*a,x[None]),0)
                    b=torch.cat((lam.sqrt()*b,y[None]),0)
                    if i+1 in (32,128,512):
                        s=torch.linalg.solve_triangular(r,z,upper=True)
                        ref=torch.linalg.lstsq(a,b).solution
                        torch.testing.assert_close(s,ref,atol=1e-6,rtol=1e-6)
                print({"seed": seed,"d": d,"decay": decay,"error": float((s-ref).abs().max())},flush=True)
if __name__=="__main__": main()
