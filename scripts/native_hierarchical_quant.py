import torch
from native_packed_retrieval import pack, unpack
from torch.nn.functional import normalize


def search(q,k,c,s,e,groups,centers,radii,mode):
    upper=q@centers.T+radii+1e-5
    best=-float("inf");idx=-1;scan=exact=0
    for j in upper.argsort(descending=True).tolist():
        if float(upper[j])<best:break
        ids=groups[j];scan+=len(ids)
        if mode=="fused":
            z=unpack(c[ids],s[ids])@q
            b=e[ids]+1e-5
            threshold=max(best,float((z-b).max()))
            ids=ids[z+b>=threshold]
        if not len(ids):continue
        exact+=len(ids)
        v,p=(k[ids]@q).max(0)
        i=int(ids[p])
        if float(v)>best or (float(v)==best and i<idx):
            best=float(v);idx=i
    return idx,scan,exact

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for spread in (.03,.15,.6):
            g=torch.Generator().manual_seed(seed)
            n=65536
            anchors=normalize(torch.randn(64,64,generator=g),dim=-1)
            k=normalize(anchors.repeat_interleave(n//64,0)+spread*torch.randn(n,64,generator=g),dim=-1)
            labels=(k@anchors.T).argmax(-1)
            groups=[torch.where(labels==j)[0] for j in range(64)]
            groups=[i for i in groups if len(i)]
            centers=torch.stack([k[i].mean(0) for i in groups])
            radii=torch.stack([(k[i]-a).norm(dim=-1).max() for i,a in zip(groups,centers)])
            c,s=pack(k);e=(k-unpack(c,s)).norm(dim=-1)
            for sigma in (.1,.3):
                q=normalize(k[torch.randint(n,(32,),generator=g)]+sigma*torch.randn(32,64,generator=g),dim=-1)
                ref=(q@k.T).argmax(-1)
                for mode in ("partition","fused"):
                    p,a,b=zip(*(search(x,k,c,s,e,groups,centers,radii,mode) for x in q))
                    assert torch.equal(torch.tensor(p),ref)
                    print({"seed": seed,"spread": spread,"sigma": sigma,"mode": mode,"scan_fraction": sum(a)/(32*n),"exact_fraction": sum(b)/(32*n)},flush=True)
if __name__=="__main__":main()
