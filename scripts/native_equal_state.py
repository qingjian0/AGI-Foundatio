import torch
from native_rls_memory import update
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (64,128,256,512):
                keys=torch.randn(n,d)
                v=normalize(torch.randn(n,d),dim=-1)
                for mode in ("delta","rls_full","rls_half"):
                    # half key dimension: state 0.75*d*d, versus delta d*d
                    h=d//2 if mode=="rls_half" else d
                    k=normalize(keys[:,:h],dim=-1)
                    s=torch.zeros(h,d)
                    p=torch.eye(h)/.1 if mode!="delta" else None
                    for a,b in zip(k,v):
                        if p is None:
                            s=s+a[:,None]*(b-a@s)[None,:]
                        else:
                            s,p=update(s,p,a,b)
                    acc=((normalize(k@s,dim=-1)@v.T).argmax(-1)==torch.arange(n)).float().mean()
                    print({"seed": seed,"d": d,"n": n,"mode": mode,"state": s.numel()+(p.numel() if p is not None else 0),"accuracy": float(acc)},flush=True)
if __name__=="__main__": main()
