import torch
from native_packed_retrieval import pack, unpack
from native_retrieval_margin import sample
from torch import nn
from torch.nn.functional import cross_entropy, normalize


def quant(k):
    s=k.detach().abs().amax(-1,keepdim=True).clamp_min(1e-12)/7
    z=(k/s).round().clamp(-7,7)*s
    return k+(z-k).detach()

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for aware in (False,True):
            torch.manual_seed(seed)
            m=nn.Linear(32,32,bias=False)
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            g=torch.Generator().manual_seed(seed+100)
            for _ in range(500):
                q,k=sample(g,16,256)
                q=normalize(m(q),dim=-1)
                k=normalize(m(k),dim=-1)
                z=torch.einsum("bd,bnd->bn",q,quant(k) if aware else k)*16
                neg=z[:,1:].topk(31,dim=-1).values
                loss=cross_entropy(torch.cat((z[:,:1],neg),1),torch.zeros(16,dtype=torch.long))
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for n in (256,2048,16384):
                    q,k=sample(torch.Generator().manual_seed(999),64,n)
                    q=normalize(m(q),dim=-1)
                    k=normalize(m(k),dim=-1)
                    c,s=pack(k.flatten(0,1))
                    h=unpack(c,s).reshape_as(k)
                    z=torch.einsum("bd,bnd->bn",q,k)
                    a=torch.einsum("bd,bnd->bn",q,h)
                    print({"seed": seed,"aware": aware,"n": n,"exact": float((z.argmax(-1)==0).float().mean()),"quant": float((a.argmax(-1)==0).float().mean()),"agreement": float((a.argmax(-1)==z.argmax(-1)).float().mean()),"residual": float((k-h).norm(dim=-1).mean())},flush=True)
if __name__=="__main__":main()
