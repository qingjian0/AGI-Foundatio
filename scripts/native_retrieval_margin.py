import torch
from torch import nn
from torch.nn.functional import cross_entropy, normalize


def sample(g,b,n):
    k=torch.randn(b,n,32,generator=g)
    q=k[:,0]+.8*torch.randn(b,32,generator=g)
    q[:,16:]=torch.randn(b,16,generator=g)*3
    return q,k
def scores(m,q,k):
    return torch.einsum("bd,bnd->bn",normalize(m(q),dim=-1),normalize(m(k),dim=-1))*16
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for hard in (False,True):
            torch.manual_seed(seed)
            m=nn.Linear(32,32,bias=False)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for _ in range(500):
                q,k=sample(g,16,256)
                z=scores(m,q,k)
                neg=z[:,1:].topk(31,dim=-1).values if hard else z[:,1:32]
                loss=cross_entropy(torch.cat((z[:,:1],neg),1),torch.zeros(16,dtype=torch.long))
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for n in (32,256,2048,16384):
                    q,k=sample(torch.Generator().manual_seed(999),64,n)
                    z=scores(m,q,k)
                    margin=z[:,0]-z[:,1:].amax(-1)
                    print({"seed": seed,"hard": hard,"n": n,"accuracy": float((margin>0).float().mean()),"margin": float(margin.mean())},flush=True)
if __name__=="__main__":main()
