import torch
from native_packed_retrieval import pack, unpack
from torch.nn.functional import normalize


def retrieve(q,k,c,s,error,block=2048):
    lower=q.new_full((len(q),),-float("inf"))
    norm=q.norm(dim=-1,keepdim=True)
    for i in range(0,len(k),block):
        z=q@unpack(c[i:i+block],s[i:i+block]).T
        bound=norm*error[i:i+block]+1e-5
        lower=torch.maximum(lower,(z-bound).amax(-1))
    best=q.new_full((len(q),),-float("inf"))
    pred=torch.zeros(len(q),dtype=torch.long)
    counts=torch.zeros(len(q),dtype=torch.long)
    for i in range(0,len(k),block):
        z=q@unpack(c[i:i+block],s[i:i+block]).T
        bound=norm*error[i:i+block]+1e-5
        rows,cols=torch.where(z+bound>=lower[:,None])
        counts.scatter_add_(0,rows,torch.ones_like(rows))
        exact=(q[rows]*k[cols+i]).sum(-1)
        for row in rows.unique():
            mask=rows==row
            v,j=exact[mask].max(0)
            idx=cols[mask][j]+i
            if v>best[row] or (v==best[row] and idx<pred[row]):
                best[row]=v;pred[row]=idx
    return pred,counts

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (1024,16384,65536):
            g=torch.Generator().manual_seed(seed)
            k=normalize(torch.randn(n,64,generator=g),dim=-1)
            c,s=pack(k)
            error=(k-unpack(c,s)).norm(dim=-1)
            target=torch.randint(n,(64,),generator=g)
            noise=torch.randn(64,64,generator=g)
            for sigma in (.1,.3,.6):
                q=normalize(k[target]+sigma*noise,dim=-1)
                pred,count=retrieve(q,k,c,s,error)
                ref=(q@k.T).argmax(-1)
                assert torch.equal(pred,ref)
                print({"seed": seed,"n": n,"sigma": sigma,"recall": float((pred==ref).float().mean()),"mean_candidates": float(count.float().mean()),"max_candidates": int(count.max()),"fraction": float(count.float().mean()/n),"code_bytes": c.numel()+4*(s.numel()+error.numel())},flush=True)
if __name__=="__main__":main()
