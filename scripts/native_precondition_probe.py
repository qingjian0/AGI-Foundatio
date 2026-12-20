"""Independent online least-squares diagnostic, not paper reproduction."""
import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (16,64,128,256):
                k=normalize(torch.randn(n,d),dim=-1)
                v=normalize(torch.randn(n,d),dim=-1)
                for mode in ("delta","diagonal","ridge"):
                    s=torch.zeros(d,d)
                    c=torch.ones(d)
                    if mode=="ridge":
                        s=torch.linalg.solve(k.T@k+.1*torch.eye(d),k.T@v)
                    else:
                        for a,b in zip(k,v):
                            if mode=="diagonal":
                                c=c+a.square()
                                u=a/c
                                u=u/(a@u).clamp_min(1e-8)
                            else:
                                u=a
                            s=s+u[:,None]*(b-a@s)[None,:]
                    pred=normalize(k@s,dim=-1)
                    acc=( (pred@v.T).argmax(-1)==torch.arange(n)).float().mean()
                    print({"seed": seed,"d": d,"n": n,"mode": mode,"accuracy": float(acc),"mse": float((k@s-v).square().mean())},flush=True)
if __name__=="__main__":
    main()
