"""Untrained normalized delta memory capacity probe; not a language benchmark."""
import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(1)
    for dim in (32,64,128):
        for n in (16,32,64,128,256,512):
            scores=[]
            for seed in (17,29,43):
                torch.manual_seed(seed)
                k=F.normalize(torch.randn(n,dim),dim=-1)
                v=F.normalize(torch.randn(n,dim),dim=-1)
                s=torch.zeros(dim,dim)
                for i in range(n):
                    s+=torch.outer(k[i],v[i]-k[i]@s)
                pred=(F.normalize(k@s,dim=-1)@v.T).argmax(-1)
                scores.append((pred==torch.arange(n)).float().mean().item())
            print(dim,n,sum(scores)/len(scores),flush=True)
if __name__=="__main__":
    main()
