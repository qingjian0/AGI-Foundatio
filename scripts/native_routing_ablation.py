"""Compare routing policies using identical vectors and bank counts."""
import torch
import torch.nn.functional as F


def trial(n,seed):
    torch.manual_seed(seed)
    d,b=32,16
    k=F.normalize(torch.randn(n,d),dim=-1)
    v=F.normalize(torch.randn(n,d),dim=-1)
    scores=k@torch.randn(d,b)
    routes={"hash":scores.argmax(-1),"balanced":torch.arange(n)%b}
    for name,route in routes.items():
        s=torch.zeros(b,d,d)
        for i,j in enumerate(route):
            s[j]+=torch.outer(k[i],v[i]-k[i]@s[j])
        read=torch.bmm(k[:,None,:],s[route]).squeeze(1)
        acc=( (F.normalize(read,dim=-1)@v.T).argmax(-1)==torch.arange(n)).float().mean()
        print({"n": n,"seed": seed,"mode": name,"accuracy": float(acc),"load": torch.bincount(route,minlength=b).tolist()},flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    for n in (128,256,512,1024):
        for seed in (17,29,43):
            trial(n,seed)
