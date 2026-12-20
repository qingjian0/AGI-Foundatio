"""Random-vector capacity comparison; fixed hash routing, not learned routing."""
import torch
import torch.nn.functional as F


def trial(n,dim,banks,seed):
    torch.manual_seed(seed)
    k=F.normalize(torch.randn(n,dim),dim=-1)
    v=F.normalize(torch.randn(n,dim),dim=-1)
    router=torch.randn(dim,banks)
    route=(k@router).argmax(-1)
    s=torch.zeros(banks,dim,dim)
    for i in range(n):
        j=route[i]
        s[j]+=torch.outer(k[i],v[i]-k[i]@s[j])
    read=torch.bmm(k[:,None,:],s[route]).squeeze(1)
    pred=(F.normalize(read,dim=-1)@v.T).argmax(-1)
    return (pred==torch.arange(n)).float().mean().item()

def main():
    torch.set_num_threads(1)
    for dim,banks in ((128,1),(64,4),(32,16)):
        for n in (64,128,256,512,1024):
            scores=[trial(n,dim,banks,s) for s in (17,29,43)]
            print({"dim": dim,"banks": banks,"state_elements": banks*dim*dim,"n": n,"mean": sum(scores)/3},flush=True)
if __name__=="__main__":
    main()
