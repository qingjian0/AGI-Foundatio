import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (16,32,64,128):
            g=torch.Generator().manual_seed(seed)
            k=normalize(torch.randn(32,n,64,generator=g),dim=-1)
            v=normalize(torch.randn(32,n,32,generator=g),dim=-1)
            new=normalize(torch.randn(32,n//2,32,generator=g),dim=-1)
            target=torch.cat((new,v[:,n//2:]),1)
            for mode in ("single","integral","corrected"):
                d=64 if mode=="single" else 32
                a=normalize(k[:,:,:d],dim=-1)
                s=torch.zeros(32,d,32);h=torch.zeros_like(s) if mode!="single" else None
                for i in range(n+n//2):
                    j=i%n
                    q=a[:,j];z=v[:,j] if i<n else new[:,j]
                    e=z-torch.einsum("bd,bdv->bv",q,s)
                    s=s+q[:,:,None]*e[:,None,:]
                    if h is not None:
                        h=.95*h+.05*s
                        if mode=="corrected":
                            err=z-torch.einsum("bd,bdv->bv",q,h)
                            h=h+q[:,:,None]*err[:,None,:]
                p=a@(s if h is None else .5*(s+h))
                score=normalize(p,dim=-1)@target.transpose(1,2)
                ok=score.argmax(-1)==torch.arange(n)
                print({"seed": seed,"n": n,"mode": mode,"latest": float(ok[:,:n//2].float().mean()),"retained": float(ok[:,n//2:].float().mean()),"state_elements": d*32*(1 if h is None else 2)},flush=True)
if __name__=="__main__":main()
