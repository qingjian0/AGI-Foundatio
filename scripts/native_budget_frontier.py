import torch
from native_rls_memory import update
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64,128):
            for n in (64,256,512):
                keys=torch.randn(n,d)
                v=normalize(torch.randn(n,d),dim=-1)
                for mode,r in [('delta',d),('rls',int(.61803398875*d)),('rls',d//2),('rls',d)]:
                    k=normalize(keys[:,:r],dim=-1)
                    s=torch.zeros(r,d)
                    p=torch.eye(r)/.1 if mode=='rls' else None
                    for a,b in zip(k,v):
                        if p is None: s=s+a[:,None]*(b-a@s)[None,:]
                        else: s,p=update(s,p,a,b)
                    acc=((normalize(k@s,dim=-1)@v.T).argmax(-1)==torch.arange(n)).float().mean()
                    print({'seed': seed,'d': d,'n': n,'mode': mode,'r': r,'state': s.numel()+(0 if p is None else p.numel()),'accuracy': float(acc)},flush=True)
if __name__=='__main__': main()
