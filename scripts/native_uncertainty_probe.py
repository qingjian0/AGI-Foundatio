import torch


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32):
            k=torch.nn.functional.normalize(torch.randn(1024,d,dtype=torch.float64),dim=-1)
            truth=torch.randn(d,d,dtype=k.dtype)
            y=k@truth
            noise=torch.where(torch.arange(1024)%4==0,1.,.05).double()
            obs=y+noise[:,None]*torch.randn_like(y)
            for mode in ('full','diagonal','isotropic'):
                for informed in (False,True):
                    p=torch.eye(d,dtype=k.dtype)
                    s=torch.zeros_like(p)
                    err=[]
                    for t,(x,v) in enumerate(zip(k,obs)):
                        p=p+1e-5*torch.eye(d,dtype=k.dtype)
                        u=p@x
                        r=noise[t].square() if informed else .25
                        den=r+x@u
                        s+=u[:,None]*(v-x@s)[None,:]/den
                        p-=u[:,None]*u[None,:]/den
                        if mode=='diagonal':p=torch.diag(p.diag())
                        if mode=='isotropic':p=torch.eye(d,dtype=k.dtype)*p.diag().mean()
                        assert p.diag().min()>0
                        if t>=512:err.append(float((x@s-y[t]).square().mean()))
                    print({'seed': seed,'d': d,'mode': mode,'informed': informed,'mse': sum(err)/len(err),'covariance_elements': {'full':d*d,'diagonal':d,'isotropic':1}[mode]},flush=True)
if __name__=='__main__':main()
